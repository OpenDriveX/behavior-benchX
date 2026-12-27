/*
 * Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
 * SPDX-License-Identifier: AGPL-3.0
 *
 * This source code is derived from PufferDrive V2.0
 * (https://github.com/Emerge-Lab/PufferDrive/)
 * Copyright (c) 2026 PufferDrive, licensed under the MIT license.
 */

#include <Python.h>
#include <ATen/Operators.h>
#include <ATen/Parallel.h>
#include <torch/all.h>
#include <torch/library.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <tuple>
#include <vector>
#if defined(__unix__) || defined(__APPLE__)
#include <pthread.h>
#define BBX_CPP_HAVE_PTHREAD 1
#else
#define BBX_CPP_HAVE_PTHREAD 0
#endif

#ifndef BBX_HAVE_X86_SIMD
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define BBX_HAVE_X86_SIMD 1
#else
#define BBX_HAVE_X86_SIMD 0
#endif
#endif

#if BBX_HAVE_X86_SIMD
#include <immintrin.h>
#endif

#if defined(__GNUC__) && !defined(__clang__)
#define BBX_NO_FMA __attribute__((optimize("fp-contract=off")))
#define BBX_TARGET_AVX512 __attribute__((target("avx512f"), optimize("fp-contract=off")))
#define BBX_TARGET_AVX512_AVX2 __attribute__((target("avx512f,avx2"), optimize("fp-contract=off")))
#define BBX_TARGET_AVX2 __attribute__((target("avx2"), optimize("fp-contract=off")))
#define BBX_TARGET_AVX512_FMA __attribute__((target("avx512f,fma")))
#define BBX_TARGET_AVX2_FMA __attribute__((target("avx2,fma")))
#elif defined(__clang__)
#define BBX_NO_FMA
#define BBX_TARGET_AVX512 __attribute__((target("avx512f")))
#define BBX_TARGET_AVX512_AVX2 __attribute__((target("avx512f,avx2")))
#define BBX_TARGET_AVX2 __attribute__((target("avx2")))
#define BBX_TARGET_AVX512_FMA __attribute__((target("avx512f,fma")))
#define BBX_TARGET_AVX2_FMA __attribute__((target("avx2,fma")))
#else
#define BBX_NO_FMA
#define BBX_TARGET_AVX512
#define BBX_TARGET_AVX512_AVX2
#define BBX_TARGET_AVX2
#define BBX_TARGET_AVX512_FMA
#define BBX_TARGET_AVX2_FMA
#endif

extern "C" {
  /* Creates a dummy empty _C module that can be imported from Python.
     The import from Python will load the .so consisting of this file
     in this extension, so that the TORCH_LIBRARY static initializers
     below are run. */
  PyObject* PyInit__C(void)
  {
      static struct PyModuleDef module_def = {
          PyModuleDef_HEAD_INIT,
          "_C",   /* name of module */
          NULL,   /* module documentation, may be NULL */
          -1,     /* size of per-interpreter state of the module,
                     or -1 if the module keeps state in global variables. */
          NULL,   /* methods */
          NULL,   /* m_slots */
          NULL,   /* m_traverse */
          NULL,   /* m_clear */
          NULL,   /* m_free */
      };
      return PyModule_Create(&module_def);
  }
}

namespace pufferlib {

static inline bool bbx_cpu_has_avx2() {
#if BBX_HAVE_X86_SIMD
    static const bool has = (__builtin_cpu_supports("avx2") != 0);
    return has;
#else
    return false;
#endif
}

static inline bool bbx_cpu_has_avx512f_avx2() {
#if BBX_HAVE_X86_SIMD
    static const bool has = (__builtin_cpu_supports("avx512f") != 0 && __builtin_cpu_supports("avx2") != 0);
    return has;
#else
    return false;
#endif
}

static inline float bbx_min_nan_prop_f32(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) {
        return a + b;
    }
    return (a < b) ? a : b;
}

static inline bool bbx_nan_safe_lt_f64(double a, double b) {
    const bool na = std::isnan(a);
    const bool nb = std::isnan(b);
    if (na != nb) return !na;  // finite/inf before NaN (strict weak ordering)
    if (na) return false;
    return a < b;
}

void puff_advantage_row(const float* values, const float* rewards, const float* terminations,
        const float* truncations, const float* importance, float* advantages,
        float gamma, float lambda, float rho_clip, float c_clip, int64_t horizon) {
    float lastpufferlam = 0.0f;
    // values, rewards, terminations have length >= horizon + 1.
    for (int64_t t = horizon - 1; t >= 0; --t) {
        int64_t t_next = t + 1;
        // return 0.0 if truncation timestep -> invalid advantage! (next state is after the reset)
        if (truncations[t] == 1.0f) {
            advantages[t] = 0.0f;
            lastpufferlam = 0.0f; // for sequence until then we need to reset lastpufferlam
        } else {
            float nextnonterminal = 1.0f - terminations[t_next];
            float rho_t = bbx_min_nan_prop_f32(importance[t], rho_clip);
            float c_t = bbx_min_nan_prop_f32(importance[t], c_clip);
            float delta = rho_t * (rewards[t_next] + gamma * values[t_next] * nextnonterminal - values[t]);
            lastpufferlam = delta + gamma * lambda * c_t * lastpufferlam * nextnonterminal;
            advantages[t] = lastpufferlam;
        }
    }
}

void vtrace_check(const torch::Tensor& values, const torch::Tensor& rewards,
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

void puff_advantage(const float* values, const float* rewards, const float* terminations,
        const float* truncations, const float* importance, float* advantages,
        float gamma, float lambda, float rho_clip, float c_clip,
        int64_t num_steps, int64_t horizon,
        int64_t val_stride, int64_t rew_stride, int64_t term_stride,
        int64_t trunc_stride, int64_t imp_stride, int64_t adv_stride) {
    for (int64_t step = 0; step < num_steps; ++step) {
        puff_advantage_row(
            values + step * val_stride,
            rewards + step * rew_stride,
            terminations + step * term_stride,
            truncations + step * trunc_stride,
            importance + step * imp_stride,
            advantages + step * adv_stride,
            gamma, lambda, rho_clip, c_clip, horizon
        );
    }
}

void compute_puff_advantage_cpu(torch::Tensor values, torch::Tensor rewards,
        torch::Tensor terminations, torch::Tensor truncations, torch::Tensor importance, torch::Tensor advantages,
        double gamma, double lambda, double rho_clip, double c_clip) {
    TORCH_CHECK(values.dim() == 2, "Tensor must be 2D");
    TORCH_CHECK(values.device().is_cpu(), "compute_puff_advantage_cpu expects CPU tensors");
    const int64_t num_steps = values.size(0);
    const int64_t horizon = (values.size(1) > 0) ? (values.size(1) - 1) : 0;
    vtrace_check(values, rewards, terminations, truncations, importance, advantages, num_steps, horizon);
    if (num_steps <= 0 || horizon <= 0) {
        return;
    }
    auto val_c = values.contiguous();
    auto rew_c = rewards.contiguous();
    auto term_c = terminations.contiguous();
    auto trunc_c = truncations.contiguous();
    auto imp_c = importance.contiguous();
    const bool adv_contig = advantages.is_contiguous();
    auto adv_c = adv_contig ? advantages : advantages.contiguous();
    puff_advantage(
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
        horizon,
        val_c.size(1),
        rew_c.size(1),
        term_c.size(1),
        trunc_c.size(1),
        imp_c.size(1),
        adv_c.size(1)
    );
    if (!adv_contig) {
        advantages.copy_(adv_c);
    }
}

std::tuple<torch::Tensor, torch::Tensor> interpolate_polylines_batch_cpu(
        torch::Tensor px_cat,
        torch::Tensor py_cat,
        torch::Tensor offsets,
        double distance,
        double split_distance) {
    TORCH_CHECK(px_cat.device().is_cpu() && py_cat.device().is_cpu() && offsets.device().is_cpu(),
                "interpolate_polylines_batch_cpu expects CPU tensors");
    TORCH_CHECK(std::isfinite(distance) && distance > 0.0,
                "distance must be finite and > 0, got ", distance);
    TORCH_CHECK(std::isfinite(split_distance) && split_distance > 0.0,
                "split_distance must be finite and > 0, got ", split_distance);
    const double ratio = split_distance / distance;
    TORCH_CHECK(std::isfinite(ratio) && ratio >= 2.0 &&
                ratio < static_cast<double>(std::numeric_limits<int64_t>::max()),
                "split_distance / distance must be finite and >= 2, got ", ratio);
    const int64_t polyline_size = static_cast<int64_t>(ratio);
    TORCH_CHECK(polyline_size >= 2,
                "polyline_size (int(split_distance / distance)) must be >= 2, got ", polyline_size);

    auto px_c = px_cat.contiguous();
    auto py_c = py_cat.contiguous();
    auto off_c = offsets.contiguous();
    TORCH_CHECK(px_c.scalar_type() == torch::kFloat32 && py_c.scalar_type() == torch::kFloat32,
                "px_cat and py_cat must be float32");
    TORCH_CHECK(px_c.dim() == 1 && py_c.dim() == 1 && px_c.numel() == py_c.numel(),
                "px_cat and py_cat must be 1D tensors of equal length");
    TORCH_CHECK(off_c.scalar_type() == torch::kInt64 && off_c.dim() == 1 && off_c.size(0) >= 1,
                "offsets must be 1D int64 with length >= 1");

    const int64_t n_total = px_c.numel();
    const int64_t num_roads = off_c.size(0) - 1;
    const int64_t* off_ptr = off_c.data_ptr<int64_t>();
    TORCH_CHECK(off_ptr[0] >= 0 && off_ptr[0] <= n_total,
                "offsets[0] out of bounds: ", off_ptr[0], " (numel=", n_total, ")");
    for (int64_t r = 0; r < num_roads; ++r) {
        const int64_t r0 = off_ptr[r];
        const int64_t r1 = off_ptr[r + 1];
        TORCH_CHECK(r0 >= 0 && r0 <= r1 && r1 <= n_total,
                    "Invalid offsets slice [", r0, ", ", r1, ") for road ", r,
                    " (numel=", n_total, ")");
    }

    auto chunk_counts = torch::zeros({num_roads}, torch::TensorOptions().dtype(torch::kInt64));
    if (num_roads == 0) {
        return {torch::empty({0, 3, 3}, torch::TensorOptions().dtype(torch::kFloat32)), chunk_counts};
    }

    const float* px_all = px_c.data_ptr<float>();
    const float* py_all = py_c.data_ptr<float>();
    int64_t* counts_ptr = chunk_counts.data_ptr<int64_t>();

    const double two_pi = 2.0 * M_PI;

    std::vector<float> kept_x;
    std::vector<float> kept_y;
    std::vector<float> kept_dy;
    std::vector<float> kept_dx;
    const int64_t est_kept = std::max<int64_t>(px_c.numel(), 1024);
    kept_x.reserve(static_cast<size_t>(est_kept));
    kept_y.reserve(static_cast<size_t>(est_kept));
    kept_dy.reserve(static_cast<size_t>(est_kept));
    kept_dx.reserve(static_cast<size_t>(est_kept));

    std::vector<float> seglen;
    std::vector<int64_t> split_indices;
    std::vector<std::pair<int64_t, int64_t>> seg_ranges;
    std::vector<double> dist_along;

    int64_t total_chunks = 0;

    for (int64_t r = 0; r < num_roads; ++r) {
        const int64_t r0 = off_ptr[r];
        const int64_t r1 = off_ptr[r + 1];
        const int64_t n_pts = r1 - r0;
        if (n_pts < 2) {
            continue;
        }
        const float* px = px_all + r0;
        const float* py = py_all + r0;
        const int64_t n_seg = n_pts - 1;

        seglen.resize(static_cast<size_t>(n_seg));
        split_indices.clear();
        for (int64_t j = 0; j < n_seg; ++j) {
            const float dx = px[j + 1] - px[j];
            const float dy = py[j + 1] - py[j];
            const float sl = std::sqrt(dx * dx + dy * dy);
            seglen[j] = sl;
            bool split = (sl > 10.0f);
            // Lazy atan2: only needed for the <1% of segments with 3.0 < sl <= 10.0
            if (!split && j > 0 && sl > 3.0f) {
                const float hd_cur = std::atan2(dy, dx);
                const float hd_prev = std::atan2(py[j] - py[j - 1], px[j] - px[j - 1]);
                const float dh_f = std::fabs(hd_cur - hd_prev);
                const double dh = std::min(static_cast<double>(dh_f), two_pi - static_cast<double>(dh_f));
                if (dh > 0.1) {
                    split = true;
                }
            }
            if (split) {
                split_indices.push_back(j);
            }
        }

        seg_ranges.clear();
        if (split_indices.empty()) {
            seg_ranges.emplace_back(0, n_pts);
        } else {
            int64_t start = 0;
            for (int64_t si : split_indices) {
                if (si + 1 - start >= 2) {
                    seg_ranges.emplace_back(start, si + 1);
                }
                start = si + 1;
            }
            if (n_pts - start >= 2) {
                seg_ranges.emplace_back(start, n_pts);
            }
            if (seg_ranges.empty()) {
                continue;
            }
        }

        int64_t road_chunks = 0;
        for (const auto& sr : seg_ranges) {
            const int64_t s0 = sr.first;
            const int64_t s1 = sr.second;
            const int64_t len = s1 - s0;

            bool seg_finite = true;
            for (int64_t k = s0; k < s1; ++k) {
                if (!std::isfinite(px[k]) || !std::isfinite(py[k])) {
                    seg_finite = false;
                    break;
                }
            }
            if (!seg_finite) {
                continue;
            }

            dist_along.resize(static_cast<size_t>(len));
            dist_along[0] = 0.0;
            for (int64_t k = 1; k < len; ++k) {
                dist_along[k] = dist_along[k - 1] + static_cast<double>(seglen[s0 + k - 1]);
            }
            const double total_d = dist_along[len - 1];
            if (!std::isfinite(total_d) || total_d < 0.01) {
                continue;
            }

            const double n_ar_d = std::ceil(total_d / distance);
            TORCH_CHECK(std::isfinite(n_ar_d) && n_ar_d >= 0.0 &&
                        n_ar_d < static_cast<double>(std::numeric_limits<int64_t>::max() - 1),
                        "Interpolated polyline point count overflow: total_d=", total_d,
                        ", distance=", distance);
            const int64_t n_ar = static_cast<int64_t>(n_ar_d);
            // Exact count of k in [0, n_ar) with k * distance < total_d (monotonic in k)
            int64_t n_strict = n_ar;
            while (n_strict > 0 && !(static_cast<double>(n_strict - 1) * distance < total_d)) {
                --n_strict;
            }
            while (n_strict >= 2 && (total_d - static_cast<double>(n_strict - 1) * distance) < 1e-6 * distance) {
                --n_strict;
            }
            const int64_t m = n_strict + 1;
            if (m < 2) {
                continue;
            }

            int64_t num_full = 0;
            int64_t rem_start = 0;
            if (m >= polyline_size + 1) {
                num_full = (m - (polyline_size + 1)) / polyline_size + 1;
                rem_start = num_full * polyline_size;
            }
            const int64_t rem_len = m - rem_start;
            const int64_t seg_chunks = num_full + (rem_len >= 3 ? 1 : 0);
            if (seg_chunks == 0) {
                continue;
            }

            int64_t j = 0;
            auto eval_pt = [&](int64_t t, float& ox, float& oy) {
                const double x = (t == m - 1) ? total_d : (static_cast<double>(t) * distance);
                while (j + 1 < len && dist_along[j + 1] <= x) {
                    ++j;
                }
                while (j > 0 && dist_along[j] > x) {
                    --j;
                }
                double rx, ry;
                if (j >= len - 1 || x == dist_along[len - 1]) {
                    rx = static_cast<double>(px[s0 + len - 1]);
                    ry = static_cast<double>(py[s0 + len - 1]);
                } else if (x == dist_along[j]) {
                    rx = static_cast<double>(px[s0 + j]);
                    ry = static_cast<double>(py[s0 + j]);
                } else {
                    const double x0 = dist_along[j];
                    const double x1 = dist_along[j + 1];
                    const double d_x = x1 - x0;
                    const double fx0 = static_cast<double>(px[s0 + j]);
                    const double fx1 = static_cast<double>(px[s0 + j + 1]);
                    const double fy0 = static_cast<double>(py[s0 + j]);
                    const double fy1 = static_cast<double>(py[s0 + j + 1]);
                    const double sx = (fx1 - fx0) / d_x;
                    rx = sx * (x - x0) + fx0;
                    if (std::isnan(rx)) {
                        rx = sx * (x - x1) + fx1;
                    }
                    const double sy = (fy1 - fy0) / d_x;
                    ry = sy * (x - x0) + fy0;
                    if (std::isnan(ry)) {
                        ry = sy * (x - x1) + fy1;
                    }
                }
                ox = static_cast<float>(rx);
                oy = static_cast<float>(ry);
            };

            auto push_idx = [&](int64_t idx) {
                float x0, y0, x1, y1;
                if (idx < m - 1) {
                    eval_pt(idx, x0, y0);
                    eval_pt(idx + 1, x1, y1);
                    kept_x.push_back(x0);
                    kept_y.push_back(y0);
                    kept_dy.push_back(y1 - y0);
                    kept_dx.push_back(x1 - x0);
                } else {
                    eval_pt(m - 2, x0, y0);
                    eval_pt(m - 1, x1, y1);
                    if (x1 == x0 && y1 == y0 && m >= 3) {
                        float xp, yp;
                        eval_pt(m - 3, xp, yp);
                        kept_x.push_back(x1);
                        kept_y.push_back(y1);
                        kept_dy.push_back(y0 - yp);
                        kept_dx.push_back(x0 - xp);
                    } else {
                        kept_x.push_back(x1);
                        kept_y.push_back(y1);
                        kept_dy.push_back(y1 - y0);
                        kept_dx.push_back(x1 - x0);
                    }
                }
            };

            if (num_full > 0) {
                const int64_t mid_off = polyline_size / 2;
                const int64_t end_off = polyline_size;
                // First chunk start point (b = 0)
                float bx, by, b1x, b1y;
                eval_pt(0, bx, by);
                eval_pt(1, b1x, b1y);
                float bdy = b1y - by;
                float bdx = b1x - bx;
                for (int64_t k = 0; k < num_full; ++k) {
                    const int64_t b = k * polyline_size;
                    // Pt 0 (reused from previous chunk's end point for k > 0!)
                    kept_x.push_back(bx);
                    kept_y.push_back(by);
                    kept_dy.push_back(bdy);
                    kept_dx.push_back(bdx);
                    // Pt 1 (midpoint)
                    push_idx(b + mid_off);
                    // Pt 2 (endpoint, also seeds next chunk's start point when b + end_off < m - 1)
                    const int64_t eidx = b + end_off;
                    if (eidx < m - 1) {
                        eval_pt(eidx, bx, by);
                        eval_pt(eidx + 1, b1x, b1y);
                        bdy = b1y - by;
                        bdx = b1x - bx;
                        kept_x.push_back(bx);
                        kept_y.push_back(by);
                        kept_dy.push_back(bdy);
                        kept_dx.push_back(bdx);
                    } else {
                        push_idx(eidx);
                    }
                }
            }
            if (rem_len >= 3) {
                if (num_full > 0 && rem_start < m - 1) {
                    // rem_start == last full chunk's endpoint; already evaluated if we wanted,
                    // or call push_idx cleanly (rem_len >= 3 happens at most once per road).
                    push_idx(rem_start);
                } else {
                    push_idx(rem_start);
                }
                push_idx(rem_start + (rem_len - 1) / 2);
                push_idx(rem_start + rem_len - 1);
            }
            road_chunks += seg_chunks;
            total_chunks += seg_chunks;
        }
        counts_ptr[r] = road_chunks;
    }

    if (total_chunks == 0) {
        return {torch::empty({0, 3, 3}, torch::TensorOptions().dtype(torch::kFloat32)), chunk_counts};
    }

    // Compute headings ONLY for the 3*total_chunks kept points in ONE vectorized at::atan2 call
    const int64_t total_kept = total_chunks * 3;
    auto dy_t = torch::from_blob(kept_dy.data(), {total_kept}, torch::kFloat32);
    auto dx_t = torch::from_blob(kept_dx.data(), {total_kept}, torch::kFloat32);
    auto h_t = at::atan2(dy_t, dx_t);
    const float* h_ptr = h_t.data_ptr<float>();

    auto out = torch::empty({total_chunks, 3, 3}, torch::TensorOptions().dtype(torch::kFloat32));
    float* out_ptr = out.data_ptr<float>();
    const float* kx_p = kept_x.data();
    const float* ky_p = kept_y.data();
    for (int64_t i = 0; i < total_kept; ++i) {
        out_ptr[i * 3 + 0] = kx_p[i];
        out_ptr[i * 3 + 1] = ky_p[i];
        out_ptr[i * 3 + 2] = h_ptr[i];
    }

    return {out, chunk_counts};
}

struct Hash128 {
    uint64_t lo;
    uint64_t hi;
    bool operator==(const Hash128& o) const { return lo == o.lo && hi == o.hi; }
};

static inline uint64_t bbx_fmix64(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}

static inline Hash128 bbx_hash128_bytes(const void* data, size_t nbytes, Hash128 seed = {14695981039346656037ULL, 0x9e3779b97f4a7c15ULL}) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h0 = seed.lo ^ 0x9e3779b97f4a7c15ULL;
    uint64_t h1 = seed.hi ^ 0xbf58476d1ce4e5b9ULL;
    uint64_t h2 = seed.lo ^ 0x94d049bb133111ebULL;
    uint64_t h3 = seed.hi ^ 0x517cc1b727220a95ULL;
    size_t i = 0;
    for (; i + 32 <= nbytes; i += 32) {
        uint64_t w0, w1, w2, w3;
        std::memcpy(&w0, p + i + 0, 8);
        std::memcpy(&w1, p + i + 8, 8);
        std::memcpy(&w2, p + i + 16, 8);
        std::memcpy(&w3, p + i + 24, 8);
        h0 = (h0 ^ w0) * 1099511628211ULL;
        h1 = (h1 ^ w1) * 1099511628211ULL;
        h2 = (h2 ^ w2) * 1099511628211ULL;
        h3 = (h3 ^ w3) * 1099511628211ULL;
    }
    uint64_t lo = h0 ^ (h2 * 0x9e3779b97f4a7c15ULL);
    uint64_t hi = h1 ^ (h3 * 0xbf58476d1ce4e5b9ULL);
    for (; i + 8 <= nbytes; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        lo = (lo ^ w) * 1099511628211ULL;
        hi = (hi ^ (w * 0x94d049bb133111ebULL)) * 1099511628211ULL;
    }
    for (; i < nbytes; ++i) {
        const uint64_t b = static_cast<uint64_t>(p[i]);
        lo = (lo ^ b) * 1099511628211ULL;
        hi = (hi ^ (b + 131ULL)) * 1099511628211ULL;
    }
    return {bbx_fmix64(lo ^ static_cast<uint64_t>(nbytes)), bbx_fmix64(hi ^ (static_cast<uint64_t>(nbytes) * 0x9e3779b97f4a7c15ULL))};
}

// ============================================================================
// Exact 6D/4D KD-Tree Cache for Map Token Codebook Matching (K ~ 1024)
// - Compact 64B cache-line 4D float32 child-pair boxes (rounded conservatively
//   via nextafterf) compute left+right child distances in 6 AVX instructions.
// - 16-wide AVX-512 / 8-wide AVX2 float32 leaf screening + exact float64 check.
// ============================================================================
struct MapKdNode {
    double bmin[6];
    double bmax[6];
    int32_t left;   // >= 0: left child node index; -1: leaf
    int32_t right;  // >= 0: right child node index; for leaf: start in leaf arrays
    int32_t count;  // for leaf: number of points in leaf
    int32_t axis;   // split axis (0..5) for internal node
};

struct alignas(64) MapKdNode4F {
    // Low 4 floats: left child 4D AABB; High 4 floats: right child 4D AABB
    float min_lr[8];
    float max_lr[8];
};

struct MapKdTree {
    int64_t K = 0;
    int64_t handle = 0;
    bool zero_pt0 = false;
    bool has_f32_fast = false;
    bool exact_valid = true;
    double max_sq_f = 0.0;
    Hash128 hash = {0, 0};
    std::vector<MapKdNode> nodes;
    std::vector<MapKdNode4F> nodes4f;
    std::vector<double> pts;    // [K * 6] ordered by leaf
    std::vector<double> sq;     // [K + 16] padded for SIMD loads
    std::vector<double> px0, py0, px1, py1, px2, py2; // [K + 16] leaf-ordered SoA
    std::vector<float> px1_f, py1_f, px2_f, py2_f, sq_f; // [K + 16] leaf-ordered f32 SoA
    std::vector<double> orig_px0, orig_py0, orig_px1, orig_py1, orig_px2, orig_py2, orig_sq; // [K] original-order for O(1) seeding & non-finite fallback
    std::vector<int64_t> orig;  // [K] original codebook index
};

static std::mutex g_map_kd_mutex;
static std::vector<std::shared_ptr<const MapKdTree>> g_map_kd_cache;
static int64_t g_map_kd_next_handle = 1;

static inline float bbx_f32_down(double v) {
    if (!std::isfinite(v)) return -std::numeric_limits<float>::infinity();
    float f = static_cast<float>(v);
    if (static_cast<double>(f) > v) {
        f = std::nextafter(f, -std::numeric_limits<float>::infinity());
    }
    return f;
}

static inline float bbx_f32_up(double v) {
    if (!std::isfinite(v)) return std::numeric_limits<float>::infinity();
    float f = static_cast<float>(v);
    if (static_cast<double>(f) < v) {
        f = std::nextafter(f, std::numeric_limits<float>::infinity());
    }
    return f;
}

static std::shared_ptr<const MapKdTree> get_map_kd_by_handle(int64_t handle, int64_t K) {
    if (handle <= 0) return nullptr;
    struct TlEntry {
        int64_t handle = 0;
        std::shared_ptr<const MapKdTree> tree;
    };
    thread_local TlEntry tl_cache[4];
    thread_local int tl_next = 0;
    for (int i = 0; i < 4; ++i) {
        if (tl_cache[i].handle == handle && tl_cache[i].tree) {
            return (tl_cache[i].tree->K == K) ? tl_cache[i].tree : nullptr;
        }
    }
    std::shared_ptr<const MapKdTree> found;
    {
        std::lock_guard<std::mutex> lk(g_map_kd_mutex);
        for (const auto& entry : g_map_kd_cache) {
            if (entry->handle == handle) {
                found = entry;
                break;
            }
        }
    }
    if (!found) return nullptr;
    tl_cache[tl_next] = {handle, found};
    tl_next = (tl_next + 1) & 3;
    return (found->K == K) ? found : nullptr;
}

static std::shared_ptr<const MapKdTree> get_or_build_map_kd(
        const double* s_ptr, const double* sq_ptr, int64_t K) {
    Hash128 h = bbx_hash128_bytes(s_ptr, static_cast<size_t>(K) * 6 * sizeof(double));
    h = bbx_hash128_bytes(sq_ptr, static_cast<size_t>(K) * sizeof(double), h);
    {
        std::lock_guard<std::mutex> lk(g_map_kd_mutex);
        for (const auto& entry : g_map_kd_cache) {
            if (entry->K == K && entry->hash == h) {
                return entry;
            }
        }
    }

    auto tree = std::make_shared<MapKdTree>();
    tree->K = K;
    tree->hash = h;
    bool all_zero_pt0 = true;
    bool all_finite_small = true;
    bool exact_valid = true;
    double max_sq_abs = 0.0;
    for (int64_t k = 0; k < K; ++k) {
        if (s_ptr[k * 6 + 0] != 0.0 || s_ptr[k * 6 + 1] != 0.0) {
            all_zero_pt0 = false;
        }
        const double sqv = sq_ptr[k];
        if (!std::isfinite(sqv)) {
            all_finite_small = false;
            exact_valid = false;
        } else {
            if (std::fabs(sqv) > 1e10) {
                all_finite_small = false;
            } else if (std::fabs(sqv) > max_sq_abs) {
                max_sq_abs = std::fabs(sqv);
            }
        }
        double norm2 = 0.0;
        for (int j = 0; j < 6; ++j) {
            const double v = s_ptr[k * 6 + j];
            if (!std::isfinite(v)) {
                all_finite_small = false;
                exact_valid = false;
            } else {
                norm2 += v * v;
                if (j >= 2 && std::fabs(v) > 1e5) {
                    all_finite_small = false;
                }
            }
        }
        if (exact_valid && (!std::isfinite(norm2) || std::fabs(sqv - norm2) > 1e-9 * (1.0 + norm2))) {
            exact_valid = false;
            all_finite_small = false;
        }
    }
    tree->zero_pt0 = all_zero_pt0;
    tree->exact_valid = exact_valid;
    tree->has_f32_fast = all_zero_pt0 && all_finite_small && exact_valid;
    tree->max_sq_f = max_sq_abs;

    std::vector<int64_t> perm(static_cast<size_t>(K));
    std::iota(perm.begin(), perm.end(), 0);
    tree->nodes.reserve(static_cast<size_t>(K) / 8 + 16);
    tree->pts.resize(static_cast<size_t>(K) * 6);
    const size_t K_pad = static_cast<size_t>(K) + 16;
    tree->sq.assign(K_pad, std::numeric_limits<double>::infinity());
    tree->px0.assign(K_pad, 0.0); tree->py0.assign(K_pad, 0.0);
    tree->px1.assign(K_pad, 0.0); tree->py1.assign(K_pad, 0.0);
    tree->px2.assign(K_pad, 0.0); tree->py2.assign(K_pad, 0.0);
    tree->px1_f.assign(K_pad, 0.0f); tree->py1_f.assign(K_pad, 0.0f);
    tree->px2_f.assign(K_pad, 0.0f); tree->py2_f.assign(K_pad, 0.0f);
    tree->sq_f.assign(K_pad, std::numeric_limits<float>::infinity());
    tree->orig_px0.resize(static_cast<size_t>(K));
    tree->orig_py0.resize(static_cast<size_t>(K));
    tree->orig_px1.resize(static_cast<size_t>(K));
    tree->orig_py1.resize(static_cast<size_t>(K));
    tree->orig_px2.resize(static_cast<size_t>(K));
    tree->orig_py2.resize(static_cast<size_t>(K));
    tree->orig_sq.resize(static_cast<size_t>(K));
    tree->orig.resize(static_cast<size_t>(K));
    for (int64_t k = 0; k < K; ++k) {
        tree->orig_px0[k] = s_ptr[k * 6 + 0];
        tree->orig_py0[k] = s_ptr[k * 6 + 1];
        tree->orig_px1[k] = s_ptr[k * 6 + 2];
        tree->orig_py1[k] = s_ptr[k * 6 + 3];
        tree->orig_px2[k] = s_ptr[k * 6 + 4];
        tree->orig_py2[k] = s_ptr[k * 6 + 5];
        tree->orig_sq[k] = sq_ptr[k];
    }

    constexpr int64_t LEAF_MAX = 16;
    auto build = [&](auto& self, int64_t lo, int64_t hi) -> int32_t {
        const int32_t nid = static_cast<int32_t>(tree->nodes.size());
        tree->nodes.emplace_back();
        double bmin[6], bmax[6];
        const double* p0 = s_ptr + perm[lo] * 6;
        for (int d = 0; d < 6; ++d) bmin[d] = bmax[d] = p0[d];
        for (int64_t i = lo + 1; i < hi; ++i) {
            const double* pi = s_ptr + perm[i] * 6;
            for (int d = 0; d < 6; ++d) {
                if (pi[d] < bmin[d]) bmin[d] = pi[d];
                if (pi[d] > bmax[d]) bmax[d] = pi[d];
            }
        }
        int best_axis = 0;
        double best_span = bmax[0] - bmin[0];
        for (int d = 1; d < 6; ++d) {
            double sp = bmax[d] - bmin[d];
            if (sp > best_span) {
                best_span = sp;
                best_axis = d;
            }
        }
        if (hi - lo <= LEAF_MAX || !(best_span > 0.0)) {
            MapKdNode& nd = tree->nodes[nid];
            for (int d = 0; d < 6; ++d) { nd.bmin[d] = bmin[d]; nd.bmax[d] = bmax[d]; }
            nd.left = -1;
            nd.right = static_cast<int32_t>(lo);
            nd.count = static_cast<int32_t>(hi - lo);
            nd.axis = best_axis;
            return nid;
        }
        const int64_t mid = lo + (hi - lo) / 2;
        std::nth_element(perm.begin() + lo, perm.begin() + mid, perm.begin() + hi,
            [&](int64_t a, int64_t b) { return bbx_nan_safe_lt_f64(s_ptr[a * 6 + best_axis], s_ptr[b * 6 + best_axis]); });
        const int32_t lc = self(self, lo, mid);
        const int32_t rc = self(self, mid, hi);
        MapKdNode& nd = tree->nodes[nid];
        for (int d = 0; d < 6; ++d) { nd.bmin[d] = bmin[d]; nd.bmax[d] = bmax[d]; }
        nd.left = lc;
        nd.right = rc;
        nd.count = 0;
        nd.axis = best_axis;
        return nid;
    };
    build(build, 0, K);

    for (int64_t i = 0; i < K; ++i) {
        const int64_t ok = perm[i];
        tree->orig[i] = ok;
        tree->sq[i] = sq_ptr[ok];
        const double* src = s_ptr + ok * 6;
        tree->px0[i] = src[0]; tree->py0[i] = src[1];
        tree->px1[i] = src[2]; tree->py1[i] = src[3];
        tree->px2[i] = src[4]; tree->py2[i] = src[5];
        tree->px1_f[i] = static_cast<float>(src[2]);
        tree->py1_f[i] = static_cast<float>(src[3]);
        tree->px2_f[i] = static_cast<float>(src[4]);
        tree->py2_f[i] = static_cast<float>(src[5]);
        tree->sq_f[i] = static_cast<float>(sq_ptr[ok]);
        std::memcpy(tree->pts.data() + i * 6, src, 6 * sizeof(double));
    }

    if (tree->has_f32_fast) {
        const size_t nn = tree->nodes.size();
        tree->nodes4f.resize(nn);
        for (size_t nid = 0; nid < nn; ++nid) {
            const MapKdNode& nd = tree->nodes[nid];
            if (nd.left >= 0) {
                const MapKdNode& ln = tree->nodes[nd.left];
                const MapKdNode& rn = tree->nodes[nd.right];
                MapKdNode4F& n4 = tree->nodes4f[nid];
                for (int d = 0; d < 4; ++d) {
                    n4.min_lr[d] = bbx_f32_down(ln.bmin[d + 2]);
                    n4.max_lr[d] = bbx_f32_up(ln.bmax[d + 2]);
                    n4.min_lr[d + 4] = bbx_f32_down(rn.bmin[d + 2]);
                    n4.max_lr[d + 4] = bbx_f32_up(rn.bmax[d + 2]);
                }
            }
        }
    }

    {
        std::lock_guard<std::mutex> lk(g_map_kd_mutex);
        for (const auto& entry : g_map_kd_cache) {
            if (entry->K == K && entry->hash == h) {
                return entry;
            }
        }
        tree->handle = g_map_kd_next_handle++;
        if (g_map_kd_cache.size() >= 8) {
            g_map_kd_cache.erase(g_map_kd_cache.begin());
        }
        g_map_kd_cache.push_back(tree);
    }
    return tree;
}

int64_t prepare_map_codebook_cpu(torch::Tensor sample_flat_f64, torch::Tensor sample_sq_f64) {
    TORCH_CHECK(sample_flat_f64.device().is_cpu() && sample_sq_f64.device().is_cpu(),
                "prepare_map_codebook_cpu expects CPU tensors");
    auto sf = sample_flat_f64.contiguous();
    auto ssq = sample_sq_f64.contiguous();
    TORCH_CHECK(sf.scalar_type() == torch::kFloat64 && ssq.scalar_type() == torch::kFloat64,
                "prepare_map_codebook_cpu expects float64 tensors");
    TORCH_CHECK(sf.dim() == 2 && sf.size(1) == 6 && ssq.dim() == 1 && ssq.size(0) == sf.size(0),
                "prepare_map_codebook_cpu shape mismatch");
    const int64_t K = sf.size(0);
    TORCH_CHECK(K > 0, "sample_flat_f64 must be non-empty");
    return get_or_build_map_kd(sf.data_ptr<double>(), ssq.data_ptr<double>(), K)->handle;
}

static inline double map_box_dist_sq(const double t[6], const MapKdNode& nd) {
    double d2 = 0.0;
    for (int d = 0; d < 6; ++d) {
        double v = 0.0;
        if (t[d] < nd.bmin[d]) v = nd.bmin[d] - t[d];
        else if (t[d] > nd.bmax[d]) v = t[d] - nd.bmax[d];
        d2 += v * v;
    }
    return d2;
}

static inline double map_box_dist_sq_4d(double t2, double t3, double t4, double t5, const MapKdNode& nd) {
    double v2 = 0.0, v3 = 0.0, v4 = 0.0, v5 = 0.0;
    if (t2 < nd.bmin[2]) v2 = nd.bmin[2] - t2; else if (t2 > nd.bmax[2]) v2 = t2 - nd.bmax[2];
    if (t3 < nd.bmin[3]) v3 = nd.bmin[3] - t3; else if (t3 > nd.bmax[3]) v3 = t3 - nd.bmax[3];
    if (t4 < nd.bmin[4]) v4 = nd.bmin[4] - t4; else if (t4 > nd.bmax[4]) v4 = t4 - nd.bmax[4];
    if (t5 < nd.bmin[5]) v5 = nd.bmin[5] - t5; else if (t5 > nd.bmax[5]) v5 = t5 - nd.bmax[5];
    return v2 * v2 + v3 * v3 + v4 * v4 + v5 * v5;
}

BBX_NO_FMA static int64_t match_map_query_nonfinite_exact(
        double t0, double t1, double t2, double t3, double t4, double t5,
        const MapKdTree& tree) {
    if (std::isnan(t0) || std::isnan(t1) || std::isnan(t2) ||
        std::isnan(t3) || std::isnan(t4) || std::isnan(t5)) {
        return 0;
    }
    double best_score = std::numeric_limits<double>::infinity();
    int64_t best_k = 0;
    for (int64_t k = 0; k < tree.K; ++k) {
        const double dot = (((t0 * tree.orig_px0[k] + t1 * tree.orig_py0[k])
                           + t2 * tree.orig_px1[k]) + t3 * tree.orig_py1[k])
                         + (t4 * tree.orig_px2[k] + t5 * tree.orig_py2[k]);
        const double sc = tree.orig_sq[k] - 2.0 * dot;
        if (std::isnan(sc)) return k;
        if (sc < best_score) {
            best_score = sc;
            best_k = k;
        }
    }
    return best_k;
}

#if BBX_HAVE_X86_SIMD
BBX_TARGET_AVX2 static inline double map_box_dist_sq_4d_avx2(
        __m256d vt, __m256d vzero, const MapKdNode& nd) {
    const __m256d bmin = _mm256_loadu_pd(nd.bmin + 2);
    const __m256d bmax = _mm256_loadu_pd(nd.bmax + 2);
    const __m256d v = _mm256_max_pd(vzero, _mm256_max_pd(_mm256_sub_pd(bmin, vt), _mm256_sub_pd(vt, bmax)));
    const __m256d v2 = _mm256_mul_pd(v, v);
    // Horizontal sum of 4 doubles without FMA
    const __m128d lo = _mm256_castpd256_pd128(v2);
    const __m128d hi = _mm256_extractf128_pd(v2, 1);
    const __m128d s2 = _mm_add_pd(lo, hi);
    return _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
}

BBX_TARGET_AVX512_AVX2 static inline int64_t match_map_query_4d_avx512(
        double t2, double t3, double t4, double t5, const MapKdTree& tree, int64_t seed_k) {
    const MapKdNode* nodes = tree.nodes.data();
    const double* px1 = tree.px1.data(); const double* py1 = tree.py1.data();
    const double* px2 = tree.px2.data(); const double* py2 = tree.py2.data();
    const double* sq = tree.sq.data();
    const int64_t* orig = tree.orig.data();

    const double t_norm_sq = ((t2 * t2 + t3 * t3) + t4 * t4) + t5 * t5;
    if (__builtin_expect(!std::isfinite(t_norm_sq) || !tree.exact_valid, 0)) {
        return match_map_query_nonfinite_exact(0.0, 0.0, t2, t3, t4, t5, tree);
    }

    double best_score = std::numeric_limits<double>::infinity();
    double best_d2 = std::numeric_limits<double>::infinity();
    int64_t best_k = 0;
    if (seed_k >= 0 && seed_k < tree.K) {
        const double sdot = ((t2 * tree.orig_px1[seed_k] + t3 * tree.orig_py1[seed_k])
                           + t4 * tree.orig_px2[seed_k]) + t5 * tree.orig_py2[seed_k];
        const double s_score = tree.orig_sq[seed_k] - 2.0 * sdot;
        const double s_d2 = t_norm_sq + s_score;
        if (std::isfinite(s_score) && std::isfinite(s_d2)) {
            best_score = s_score;
            best_d2 = s_d2;
            best_k = seed_k;
        }
    }

    // Fast 16-wide cancellation-free float32 leaf screening + 64B cache-line 4D float32
    // child-pair boxes with exact float64 verification on every passing lane (100% bit-exact).
    if (__builtin_expect(tree.has_f32_fast && t_norm_sq < 1e10, 1)) {
        const MapKdNode4F* nodes4f = tree.nodes4f.data();
        const float* px1_f = tree.px1_f.data(); const float* py1_f = tree.py1_f.data();
        const float* px2_f = tree.px2_f.data(); const float* py2_f = tree.py2_f.data();

        const float t2f = static_cast<float>(t2), t3f = static_cast<float>(t3);
        const float t4f = static_cast<float>(t4), t5f = static_cast<float>(t5);
        const __m256 vt8 = _mm256_setr_ps(t2f, t3f, t4f, t5f, t2f, t3f, t4f, t5f);
        const __m256 vzero_f = _mm256_setzero_ps();
        const __m512 vt2f = _mm512_set1_ps(t2f), vt3f = _mm512_set1_ps(t3f);
        const __m512 vt4f = _mm512_set1_ps(t4f), vt5f = _mm512_set1_ps(t5f);

        // Tight relative margin (no sq - 2*dot cancellation!): direct ||t - s||^2 in f32
        // has error <= ~1e-6 * best_d2 + 1e-10; 2e-5 * (best_d2 + 1e-4) is ~20x conservative.
        const double c_err = 8e-7 * (std::sqrt(t_norm_sq) + 1.0);
        auto make_d2_thr = [c_err](double bd2) -> float {
            if (!std::isfinite(bd2)) return std::numeric_limits<float>::infinity();
            const double b = (bd2 > 0.0) ? bd2 : 0.0;
            const double r = std::sqrt(b) + c_err;
            const double thr = r * r * (1.0 + 2e-5) + 1e-10;
            return (thr < static_cast<double>(std::numeric_limits<float>::max()))
                ? static_cast<float>(thr) : std::numeric_limits<float>::infinity();
        };
        float thresh_f = make_d2_thr(best_d2);
        __m512 vbest_d2_thr = _mm512_set1_ps(thresh_f);

        struct StackItemF { int32_t nid; float dist_sq; };
        StackItemF stack[64];
        int sp = 0;
        stack[sp++] = {0, 0.0f};
        while (sp > 0) {
            const StackItemF cur = stack[--sp];
            if (cur.dist_sq > thresh_f) continue;
            const MapKdNode& nd = nodes[cur.nid];
            if (nd.left < 0) {
                const int32_t start = nd.right;
                const int32_t end = start + nd.count;
                for (int32_t i = start; i < end; i += 16) {
                    const int32_t rem = end - i;
                    const uint32_t valid_mask = (rem >= 16) ? 0xFFFFu : ((1u << rem) - 1u);
                    const __m512 d2 = _mm512_sub_ps(vt2f, _mm512_loadu_ps(px1_f + i));
                    const __m512 d3 = _mm512_sub_ps(vt3f, _mm512_loadu_ps(py1_f + i));
                    const __m512 d4 = _mm512_sub_ps(vt4f, _mm512_loadu_ps(px2_f + i));
                    const __m512 d5 = _mm512_sub_ps(vt5f, _mm512_loadu_ps(py2_f + i));
                    const __m512 dist2_f = _mm512_add_ps(
                        _mm512_add_ps(_mm512_mul_ps(d2, d2), _mm512_mul_ps(d3, d3)),
                        _mm512_add_ps(_mm512_mul_ps(d4, d4), _mm512_mul_ps(d5, d5)));
                    uint32_t mask = static_cast<uint32_t>(_mm512_cmp_ps_mask(dist2_f, vbest_d2_thr, _CMP_LE_OQ)) & valid_mask;
                    while (mask != 0) {
                        const int lane = __builtin_ctz(mask);
                        mask &= mask - 1u;
                        const int32_t idx = i + lane;
                        const double dot = ((t2 * px1[idx] + t3 * py1[idx]) + t4 * px2[idx]) + t5 * py2[idx];
                        const double sc = sq[idx] - 2.0 * dot;
                        const int64_t ok = orig[idx];
                        if (sc < best_score || (sc == best_score && ok < best_k)) {
                            best_score = sc;
                            best_k = ok;
                            best_d2 = t_norm_sq + sc;
                            thresh_f = make_d2_thr(best_d2);
                            vbest_d2_thr = _mm512_set1_ps(thresh_f);
                        }
                    }
                }
            } else {
                const MapKdNode4F& n4 = nodes4f[cur.nid];
                const __m256 v = _mm256_max_ps(
                    vzero_f,
                    _mm256_max_ps(_mm256_sub_ps(_mm256_load_ps(n4.min_lr), vt8),
                                  _mm256_sub_ps(vt8, _mm256_load_ps(n4.max_lr))));
                const __m256 v2 = _mm256_mul_ps(v, v);
                const __m256 h1 = _mm256_hadd_ps(v2, v2);
                const __m256 h2 = _mm256_hadd_ps(h1, h1);
                const float dl = _mm_cvtss_f32(_mm256_castps256_ps128(h2));
                const float dr = _mm_cvtss_f32(_mm256_extractf128_ps(h2, 1));
                if (dl <= dr) {
                    if (dr <= thresh_f) stack[sp++] = {nd.right, dr};
                    if (dl <= thresh_f) stack[sp++] = {nd.left, dl};
                } else {
                    if (dl <= thresh_f) stack[sp++] = {nd.left, dl};
                    if (dr <= thresh_f) stack[sp++] = {nd.right, dr};
                }
            }
        }
        return best_k;
    }

    const double margin = 1e-10 * (1.0 + t_norm_sq);
    const __m256d vt4d = _mm256_setr_pd(t2, t3, t4, t5);
    const __m256d vzero = _mm256_setzero_pd();
    const __m512d vt2 = _mm512_set1_pd(t2), vt3 = _mm512_set1_pd(t3);
    const __m512d vt4 = _mm512_set1_pd(t4), vt5 = _mm512_set1_pd(t5);
    const __m512d vtwo = _mm512_set1_pd(2.0);
    __m512d vbest = _mm512_set1_pd(best_score);

    struct StackItem { int32_t nid; double dist_sq; };
    StackItem stack[64];
    int sp = 0;
    stack[sp++] = {0, 0.0};
    while (sp > 0) {
        const StackItem cur = stack[--sp];
        if (cur.dist_sq > best_d2 + margin) continue;
        const MapKdNode& nd = nodes[cur.nid];
        if (nd.left < 0) {
            const int32_t start = nd.right;
            const int32_t end = start + nd.count;
            for (int32_t i = start; i < end; i += 8) {
                const int32_t rem = end - i;
                const uint32_t valid_mask = (rem >= 8) ? 0xFFu : ((1u << rem) - 1u);
                const __m512d p2 = _mm512_mul_pd(vt2, _mm512_loadu_pd(px1 + i));
                const __m512d p3 = _mm512_mul_pd(vt3, _mm512_loadu_pd(py1 + i));
                const __m512d p4 = _mm512_mul_pd(vt4, _mm512_loadu_pd(px2 + i));
                const __m512d p5 = _mm512_mul_pd(vt5, _mm512_loadu_pd(py2 + i));
                const __m512d dot = _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(p2, p3), p4), p5);
                const __m512d score = _mm512_sub_pd(_mm512_loadu_pd(sq + i), _mm512_mul_pd(vtwo, dot));
                uint32_t mask = static_cast<uint32_t>(_mm512_cmp_pd_mask(score, vbest, _CMP_LE_OQ)) & valid_mask;
                if (mask != 0) {
                    alignas(64) double sc_a[8];
                    _mm512_store_pd(sc_a, score);
                    while (mask != 0) {
                        const int lane = __builtin_ctz(mask);
                        mask &= mask - 1u;
                        const double sc = sc_a[lane];
                        const int64_t ok = orig[i + lane];
                        if (sc < best_score || (sc == best_score && ok < best_k)) {
                            best_score = sc;
                            best_k = ok;
                            best_d2 = t_norm_sq + sc;
                            vbest = _mm512_set1_pd(best_score);
                        }
                    }
                }
            }
        } else {
            const double dl = map_box_dist_sq_4d_avx2(vt4d, vzero, nodes[nd.left]);
            const double dr = map_box_dist_sq_4d_avx2(vt4d, vzero, nodes[nd.right]);
            const double thresh = best_d2 + margin;
            if (dl <= dr) {
                if (dr <= thresh) stack[sp++] = {nd.right, dr};
                if (dl <= thresh) stack[sp++] = {nd.left, dl};
            } else {
                if (dl <= thresh) stack[sp++] = {nd.left, dl};
                if (dr <= thresh) stack[sp++] = {nd.right, dr};
            }
        }
    }
    return best_k;
}

BBX_TARGET_AVX512_AVX2 static void match_map_local_loop_avx512(
        const float* __restrict__ ch_p,
        const float* __restrict__ cos_p,
        const float* __restrict__ sin_p,
        int64_t M,
        int64_t stride_c,
        const MapKdTree& tree,
        int64_t* __restrict__ out_p) {
    int64_t prev_k = 0;
    for (int64_t m = 0; m < M; ++m) {
        const float* base = ch_p + m * 3 * stride_c;
        const float x0 = base[0], y0 = base[1];
        const float dx1 = base[stride_c + 0] - x0;
        const float dy1 = base[stride_c + 1] - y0;
        const float dx2 = base[2 * stride_c + 0] - x0;
        const float dy2 = base[2 * stride_c + 1] - y0;
        const float c = cos_p[m];
        const float s = sin_p[m];
        const double t2 = static_cast<double>(dx1 * c + dy1 * s);
        const double t3 = static_cast<double>((-dx1) * s + dy1 * c);
        const double t4 = static_cast<double>(dx2 * c + dy2 * s);
        const double t5 = static_cast<double>((-dx2) * s + dy2 * c);
        prev_k = match_map_query_4d_avx512(t2, t3, t4, t5, tree, prev_k);
        out_p[m] = prev_k;
    }
}

BBX_TARGET_AVX2 static inline int64_t match_map_query_4d_avx2(
        double t2, double t3, double t4, double t5, const MapKdTree& tree, int64_t seed_k) {
    const MapKdNode* nodes = tree.nodes.data();
    const double* px1 = tree.px1.data(); const double* py1 = tree.py1.data();
    const double* px2 = tree.px2.data(); const double* py2 = tree.py2.data();
    const double* sq = tree.sq.data();
    const int64_t* orig = tree.orig.data();

    const double t_norm_sq = ((t2 * t2 + t3 * t3) + t4 * t4) + t5 * t5;
    if (__builtin_expect(!std::isfinite(t_norm_sq) || !tree.exact_valid, 0)) {
        return match_map_query_nonfinite_exact(0.0, 0.0, t2, t3, t4, t5, tree);
    }

    double best_score = std::numeric_limits<double>::infinity();
    double best_d2 = std::numeric_limits<double>::infinity();
    int64_t best_k = 0;
    if (seed_k >= 0 && seed_k < tree.K) {
        const double sdot = ((t2 * tree.orig_px1[seed_k] + t3 * tree.orig_py1[seed_k])
                           + t4 * tree.orig_px2[seed_k]) + t5 * tree.orig_py2[seed_k];
        const double s_score = tree.orig_sq[seed_k] - 2.0 * sdot;
        const double s_d2 = t_norm_sq + s_score;
        if (std::isfinite(s_score) && std::isfinite(s_d2)) {
            best_score = s_score;
            best_d2 = s_d2;
            best_k = seed_k;
        }
    }

    if (__builtin_expect(tree.has_f32_fast && t_norm_sq < 1e10, 1)) {
        const MapKdNode4F* nodes4f = tree.nodes4f.data();
        const float* px1_f = tree.px1_f.data(); const float* py1_f = tree.py1_f.data();
        const float* px2_f = tree.px2_f.data(); const float* py2_f = tree.py2_f.data();

        const float t2f = static_cast<float>(t2), t3f = static_cast<float>(t3);
        const float t4f = static_cast<float>(t4), t5f = static_cast<float>(t5);
        const __m256 vt8 = _mm256_setr_ps(t2f, t3f, t4f, t5f, t2f, t3f, t4f, t5f);
        const __m256 vzero_f = _mm256_setzero_ps();
        const __m256 vt2f = _mm256_set1_ps(t2f), vt3f = _mm256_set1_ps(t3f);
        const __m256 vt4f = _mm256_set1_ps(t4f), vt5f = _mm256_set1_ps(t5f);

        const double c_err = 8e-7 * (std::sqrt(t_norm_sq) + 1.0);
        auto make_d2_thr = [c_err](double bd2) -> float {
            if (!std::isfinite(bd2)) return std::numeric_limits<float>::infinity();
            const double b = (bd2 > 0.0) ? bd2 : 0.0;
            const double r = std::sqrt(b) + c_err;
            const double thr = r * r * (1.0 + 2e-5) + 1e-10;
            return (thr < static_cast<double>(std::numeric_limits<float>::max()))
                ? static_cast<float>(thr) : std::numeric_limits<float>::infinity();
        };
        float thresh_f = make_d2_thr(best_d2);
        __m256 vbest_d2_thr = _mm256_set1_ps(thresh_f);

        struct StackItemF { int32_t nid; float dist_sq; };
        StackItemF stack[64];
        int sp = 0;
        stack[sp++] = {0, 0.0f};
        while (sp > 0) {
            const StackItemF cur = stack[--sp];
            if (cur.dist_sq > thresh_f) continue;
            const MapKdNode& nd = nodes[cur.nid];
            if (nd.left < 0) {
                const int32_t start = nd.right;
                const int32_t end = start + nd.count;
                for (int32_t i = start; i < end; i += 8) {
                    const int32_t rem = end - i;
                    const int valid_mask = (rem >= 8) ? 0xFF : ((1 << rem) - 1);
                    const __m256 d2 = _mm256_sub_ps(vt2f, _mm256_loadu_ps(px1_f + i));
                    const __m256 d3 = _mm256_sub_ps(vt3f, _mm256_loadu_ps(py1_f + i));
                    const __m256 d4 = _mm256_sub_ps(vt4f, _mm256_loadu_ps(px2_f + i));
                    const __m256 d5 = _mm256_sub_ps(vt5f, _mm256_loadu_ps(py2_f + i));
                    const __m256 dist2_f = _mm256_add_ps(
                        _mm256_add_ps(_mm256_mul_ps(d2, d2), _mm256_mul_ps(d3, d3)),
                        _mm256_add_ps(_mm256_mul_ps(d4, d4), _mm256_mul_ps(d5, d5)));
                    int mask = _mm256_movemask_ps(_mm256_cmp_ps(dist2_f, vbest_d2_thr, _CMP_LE_OQ)) & valid_mask;
                    while (mask != 0) {
                        const int lane = __builtin_ctz(static_cast<unsigned int>(mask));
                        mask &= mask - 1;
                        const int32_t idx = i + lane;
                        const double dot = ((t2 * px1[idx] + t3 * py1[idx]) + t4 * px2[idx]) + t5 * py2[idx];
                        const double sc = sq[idx] - 2.0 * dot;
                        const int64_t ok = orig[idx];
                        if (sc < best_score || (sc == best_score && ok < best_k)) {
                            best_score = sc;
                            best_k = ok;
                            best_d2 = t_norm_sq + sc;
                            thresh_f = make_d2_thr(best_d2);
                            vbest_d2_thr = _mm256_set1_ps(thresh_f);
                        }
                    }
                }
            } else {
                const MapKdNode4F& n4 = nodes4f[cur.nid];
                const __m256 v = _mm256_max_ps(
                    vzero_f,
                    _mm256_max_ps(_mm256_sub_ps(_mm256_load_ps(n4.min_lr), vt8),
                                  _mm256_sub_ps(vt8, _mm256_load_ps(n4.max_lr))));
                const __m256 v2 = _mm256_mul_ps(v, v);
                const __m256 h1 = _mm256_hadd_ps(v2, v2);
                const __m256 h2 = _mm256_hadd_ps(h1, h1);
                const float dl = _mm_cvtss_f32(_mm256_castps256_ps128(h2));
                const float dr = _mm_cvtss_f32(_mm256_extractf128_ps(h2, 1));
                if (dl <= dr) {
                    if (dr <= thresh_f) stack[sp++] = {nd.right, dr};
                    if (dl <= thresh_f) stack[sp++] = {nd.left, dl};
                } else {
                    if (dl <= thresh_f) stack[sp++] = {nd.left, dl};
                    if (dr <= thresh_f) stack[sp++] = {nd.right, dr};
                }
            }
        }
        return best_k;
    }

    const double margin = 1e-10 * (1.0 + t_norm_sq);
    const __m256d vt4d = _mm256_setr_pd(t2, t3, t4, t5);
    const __m256d vzero = _mm256_setzero_pd();
    const __m256d vt2 = _mm256_set1_pd(t2), vt3 = _mm256_set1_pd(t3);
    const __m256d vt4 = _mm256_set1_pd(t4), vt5 = _mm256_set1_pd(t5);
    const __m256d vtwo = _mm256_set1_pd(2.0);
    __m256d vbest = _mm256_set1_pd(best_score);

    struct StackItem { int32_t nid; double dist_sq; };
    StackItem stack[64];
    int sp = 0;
    stack[sp++] = {0, 0.0};
    while (sp > 0) {
        const StackItem cur = stack[--sp];
        if (cur.dist_sq > best_d2 + margin) continue;
        const MapKdNode& nd = nodes[cur.nid];
        if (nd.left < 0) {
            const int32_t start = nd.right;
            const int32_t end = start + nd.count;
            for (int32_t i = start; i < end; i += 4) {
                const int32_t rem = end - i;
                const int valid_mask = (rem >= 4) ? 0xF : ((1 << rem) - 1);
                const __m256d p2 = _mm256_mul_pd(vt2, _mm256_loadu_pd(px1 + i));
                const __m256d p3 = _mm256_mul_pd(vt3, _mm256_loadu_pd(py1 + i));
                const __m256d p4 = _mm256_mul_pd(vt4, _mm256_loadu_pd(px2 + i));
                const __m256d p5 = _mm256_mul_pd(vt5, _mm256_loadu_pd(py2 + i));
                const __m256d dot = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(p2, p3), p4), p5);
                const __m256d score = _mm256_sub_pd(_mm256_loadu_pd(sq + i), _mm256_mul_pd(vtwo, dot));
                int mask = _mm256_movemask_pd(_mm256_cmp_pd(score, vbest, _CMP_LE_OQ)) & valid_mask;
                if (mask != 0) {
                    alignas(32) double sc_a[4];
                    _mm256_store_pd(sc_a, score);
                    while (mask != 0) {
                        const int lane = __builtin_ctz(static_cast<unsigned int>(mask));
                        mask &= mask - 1;
                        const double sc = sc_a[lane];
                        const int64_t ok = orig[i + lane];
                        if (sc < best_score || (sc == best_score && ok < best_k)) {
                            best_score = sc;
                            best_k = ok;
                            best_d2 = t_norm_sq + sc;
                            vbest = _mm256_set1_pd(best_score);
                        }
                    }
                }
            }
        } else {
            const double dl = map_box_dist_sq_4d_avx2(vt4d, vzero, nodes[nd.left]);
            const double dr = map_box_dist_sq_4d_avx2(vt4d, vzero, nodes[nd.right]);
            const double thresh = best_d2 + margin;
            if (dl <= dr) {
                if (dr <= thresh) stack[sp++] = {nd.right, dr};
                if (dl <= thresh) stack[sp++] = {nd.left, dl};
            } else {
                if (dl <= thresh) stack[sp++] = {nd.left, dl};
                if (dr <= thresh) stack[sp++] = {nd.right, dr};
            }
        }
    }
    return best_k;
}

BBX_TARGET_AVX2 static void match_map_local_loop_avx2(
        const float* __restrict__ ch_p,
        const float* __restrict__ cos_p,
        const float* __restrict__ sin_p,
        int64_t M,
        int64_t stride_c,
        const MapKdTree& tree,
        int64_t* __restrict__ out_p) {
    int64_t prev_k = 0;
    for (int64_t m = 0; m < M; ++m) {
        const float* base = ch_p + m * 3 * stride_c;
        const float x0 = base[0], y0 = base[1];
        const float dx1 = base[stride_c + 0] - x0;
        const float dy1 = base[stride_c + 1] - y0;
        const float dx2 = base[2 * stride_c + 0] - x0;
        const float dy2 = base[2 * stride_c + 1] - y0;
        const float c = cos_p[m];
        const float s = sin_p[m];
        const double t2 = static_cast<double>(dx1 * c + dy1 * s);
        const double t3 = static_cast<double>((-dx1) * s + dy1 * c);
        const double t4 = static_cast<double>(dx2 * c + dy2 * s);
        const double t5 = static_cast<double>((-dx2) * s + dy2 * c);
        prev_k = match_map_query_4d_avx2(t2, t3, t4, t5, tree, prev_k);
        out_p[m] = prev_k;
    }
}
#endif

BBX_NO_FMA static inline int64_t match_map_query_6d_scalar(const double tr[6], const MapKdTree& tree) {
    const MapKdNode* nodes = tree.nodes.data();
    const double* pts = tree.pts.data();
    const double* sq = tree.sq.data();
    const int64_t* orig = tree.orig.data();

    const double t0 = tr[0], t1 = tr[1], t2 = tr[2], t3 = tr[3], t4 = tr[4], t5 = tr[5];
    const double t_norm_sq = t0 * t0 + t1 * t1 + t2 * t2 + t3 * t3 + t4 * t4 + t5 * t5;
    if (__builtin_expect(!std::isfinite(t_norm_sq) || !tree.exact_valid, 0)) {
        return match_map_query_nonfinite_exact(t0, t1, t2, t3, t4, t5, tree);
    }
    const double margin = 1e-10 * (1.0 + t_norm_sq);

    double best_score = std::numeric_limits<double>::infinity();
    double best_d2 = std::numeric_limits<double>::infinity();
    int64_t best_k = 0;

    struct StackItem { int32_t nid; double dist_sq; };
    StackItem stack[64];
    int sp = 0;
    stack[sp++] = {0, 0.0};
    while (sp > 0) {
        const StackItem cur = stack[--sp];
        if (cur.dist_sq > best_d2 + margin) continue;
        const MapKdNode& nd = nodes[cur.nid];
        if (nd.left < 0) {
            const int32_t start = nd.right;
            const int32_t end = start + nd.count;
            for (int32_t i = start; i < end; ++i) {
                const double* sr = pts + i * 6;
                const double dot = t0 * sr[0] + t1 * sr[1] + t2 * sr[2] + t3 * sr[3] + t4 * sr[4] + t5 * sr[5];
                const double score = sq[i] - 2.0 * dot;
                const int64_t ok = orig[i];
                if (score < best_score || (score == best_score && ok < best_k)) {
                    best_score = score;
                    best_k = ok;
                    best_d2 = t_norm_sq + score;
                }
            }
        } else {
            const double dl = map_box_dist_sq(tr, nodes[nd.left]);
            const double dr = map_box_dist_sq(tr, nodes[nd.right]);
            if (dl <= dr) {
                if (dr <= best_d2 + margin) stack[sp++] = {nd.right, dr};
                if (dl <= best_d2 + margin) stack[sp++] = {nd.left, dl};
            } else {
                if (dl <= best_d2 + margin) stack[sp++] = {nd.left, dl};
                if (dr <= best_d2 + margin) stack[sp++] = {nd.right, dr};
            }
        }
    }
    return best_k;
}

BBX_NO_FMA void match_map_tokens_kd_kernel(
        const double* __restrict__ t_ptr,
        int64_t M,
        const MapKdTree& tree,
        int64_t* __restrict__ out_ptr) {
    const bool use_avx512 = tree.zero_pt0 && bbx_cpu_has_avx512f_avx2();
    const bool use_avx2 = tree.zero_pt0 && bbx_cpu_has_avx2();
    int64_t prev_k = 0;
    for (int64_t m = 0; m < M; ++m) {
        const double* tr = t_ptr + m * 6;
#if BBX_HAVE_X86_SIMD
        if (tr[0] == 0.0 && tr[1] == 0.0) {
            if (use_avx512) {
                prev_k = match_map_query_4d_avx512(tr[2], tr[3], tr[4], tr[5], tree, prev_k);
                out_ptr[m] = prev_k;
                continue;
            }
            if (use_avx2) {
                prev_k = match_map_query_4d_avx2(tr[2], tr[3], tr[4], tr[5], tree, prev_k);
                out_ptr[m] = prev_k;
                continue;
            }
        }
#else
        (void)use_avx512;
        (void)use_avx2;
#endif
        prev_k = match_map_query_6d_scalar(tr, tree);
        out_ptr[m] = prev_k;
    }
}

BBX_NO_FMA torch::Tensor match_map_tokens_local_cpu(
        torch::Tensor chunks_f32,
        torch::Tensor cos_f32,
        torch::Tensor sin_f32,
        torch::Tensor sample_flat_f64,
        torch::Tensor sample_sq_f64,
        int64_t cb_handle) {
    TORCH_CHECK(chunks_f32.device().is_cpu() && cos_f32.device().is_cpu() && sin_f32.device().is_cpu() &&
                sample_flat_f64.device().is_cpu() && sample_sq_f64.device().is_cpu(),
                "match_map_tokens_local_cpu expects CPU tensors");
    TORCH_CHECK(chunks_f32.scalar_type() == torch::kFloat32 &&
                cos_f32.scalar_type() == torch::kFloat32 &&
                sin_f32.scalar_type() == torch::kFloat32,
                "match_map_tokens_local_cpu expects float32 chunks/cos/sin");
    TORCH_CHECK(sample_flat_f64.scalar_type() == torch::kFloat64 &&
                sample_sq_f64.scalar_type() == torch::kFloat64,
                "match_map_tokens_local_cpu expects float64 sample_flat/sample_sq");
    TORCH_CHECK(chunks_f32.dim() == 3 && chunks_f32.size(1) == 3 && chunks_f32.size(2) >= 2,
                "chunks_f32 must have shape (M, 3, >=2), got ", chunks_f32.sizes());
    const int64_t M = chunks_f32.size(0);
    TORCH_CHECK(cos_f32.dim() == 1 && cos_f32.size(0) == M,
                "cos_f32 must have shape (M,) with M=", M, ", got ", cos_f32.sizes());
    TORCH_CHECK(sin_f32.dim() == 1 && sin_f32.size(0) == M,
                "sin_f32 must have shape (M,) with M=", M, ", got ", sin_f32.sizes());
    TORCH_CHECK(sample_flat_f64.dim() == 2 && sample_flat_f64.size(1) == 6,
                "sample_flat_f64 must have shape (K, 6), got ", sample_flat_f64.sizes());
    const int64_t K = sample_flat_f64.size(0);
    TORCH_CHECK(K > 0, "sample_flat_f64 must be non-empty (K > 0)");
    TORCH_CHECK(sample_sq_f64.dim() == 1 && sample_sq_f64.size(0) == K,
                "sample_sq_f64 must have shape (K,) with K=", K, ", got ", sample_sq_f64.sizes());

    auto ch = chunks_f32.contiguous();
    auto cc = cos_f32.contiguous();
    auto sc = sin_f32.contiguous();
    auto sf = sample_flat_f64.contiguous();
    auto ssq = sample_sq_f64.contiguous();
    const int64_t stride_c = ch.size(2);
    auto out = torch::empty({M}, torch::TensorOptions().dtype(torch::kInt64));
    if (M == 0) return out;

    auto tree = get_map_kd_by_handle(cb_handle, K);
    if (!tree) {
        tree = get_or_build_map_kd(sf.data_ptr<double>(), ssq.data_ptr<double>(), K);
    }

    const float* ch_p = ch.data_ptr<float>();
    const float* cos_p = cc.data_ptr<float>();
    const float* sin_p = sc.data_ptr<float>();
    int64_t* out_p = out.data_ptr<int64_t>();
    const bool use_avx512 = tree->zero_pt0 && bbx_cpu_has_avx512f_avx2();
    const bool use_avx2 = tree->zero_pt0 && bbx_cpu_has_avx2();
#if BBX_HAVE_X86_SIMD
    if (use_avx512) {
        match_map_local_loop_avx512(ch_p, cos_p, sin_p, M, stride_c, *tree, out_p);
        return out;
    }
    if (use_avx2) {
        match_map_local_loop_avx2(ch_p, cos_p, sin_p, M, stride_c, *tree, out_p);
        return out;
    }
#else
    (void)use_avx512;
    (void)use_avx2;
#endif
    for (int64_t m = 0; m < M; ++m) {
        const float* base = ch_p + m * 3 * stride_c;
        const float x0 = base[0], y0 = base[1];
        const float dx1 = base[stride_c + 0] - x0;
        const float dy1 = base[stride_c + 1] - y0;
        const float dx2 = base[2 * stride_c + 0] - x0;
        const float dy2 = base[2 * stride_c + 1] - y0;
        const float c = cos_p[m];
        const float s = sin_p[m];
        const double t2 = static_cast<double>(dx1 * c + dy1 * s);
        const double t3 = static_cast<double>((-dx1) * s + dy1 * c);
        const double t4 = static_cast<double>(dx2 * c + dy2 * s);
        const double t5 = static_cast<double>((-dx2) * s + dy2 * c);
        const double tr[6] = {0.0, 0.0, t2, t3, t4, t5};
        out_p[m] = match_map_query_6d_scalar(tr, *tree);
    }
    return out;
}

torch::Tensor match_map_tokens_cpu(
        torch::Tensor traj_flat_f64,
        torch::Tensor sample_flat_f64,
        torch::Tensor sample_sq_f64) {
    TORCH_CHECK(traj_flat_f64.device().is_cpu() && sample_flat_f64.device().is_cpu() &&
                sample_sq_f64.device().is_cpu(),
                "match_map_tokens_cpu expects CPU tensors");
    auto tf = traj_flat_f64.contiguous();
    auto sf = sample_flat_f64.contiguous();
    auto ssq = sample_sq_f64.contiguous();
    TORCH_CHECK(tf.scalar_type() == torch::kFloat64 && sf.scalar_type() == torch::kFloat64 &&
                ssq.scalar_type() == torch::kFloat64,
                "match_map_tokens_cpu expects float64 tensors");
    TORCH_CHECK(tf.dim() == 2 && tf.size(1) == 6,
                "traj_flat_f64 must have shape (M, 6), got ", tf.sizes());
    TORCH_CHECK(sf.dim() == 2 && sf.size(1) == 6,
                "sample_flat_f64 must have shape (K, 6), got ", sf.sizes());
    const int64_t M = tf.size(0);
    const int64_t K = sf.size(0);
    TORCH_CHECK(ssq.dim() == 1 && ssq.size(0) == K,
                "sample_sq_f64 must have shape (K,) matching sample_flat_f64.size(0)=", K,
                ", got ", ssq.sizes());
    TORCH_CHECK(K > 0 || M == 0,
                "sample_flat_f64 must be non-empty when traj_flat_f64 is non-empty");
    auto out = torch::empty({M}, torch::TensorOptions().dtype(torch::kInt64));
    if (M == 0) {
        return out;
    }

    const double* t_ptr = tf.data_ptr<double>();
    const double* s_ptr = sf.data_ptr<double>();
    const double* sq_ptr = ssq.data_ptr<double>();
    int64_t* out_ptr = out.data_ptr<int64_t>();

    if (K <= 32) {
        for (int64_t m = 0; m < M; ++m) {
            const double* tr = t_ptr + m * 6;
            const double t0 = tr[0], t1 = tr[1], t2 = tr[2], t3 = tr[3], t4 = tr[4], t5 = tr[5];
            double best_score = std::numeric_limits<double>::infinity();
            int64_t best_k = 0;
            for (int64_t k = 0; k < K; ++k) {
                const double* sr = s_ptr + k * 6;
                const double dot = t0 * sr[0] + t1 * sr[1] + t2 * sr[2] + t3 * sr[3] + t4 * sr[4] + t5 * sr[5];
                const double score = sq_ptr[k] - 2.0 * dot;
                if (std::isnan(score)) {
                    best_k = k;
                    break;
                }
                if (score < best_score) {
                    best_score = score;
                    best_k = k;
                }
            }
            out_ptr[m] = best_k;
        }
        return out;
    }

    auto tree = get_or_build_map_kd(s_ptr, sq_ptr, K);
    match_map_tokens_kd_kernel(t_ptr, M, *tree, out_ptr);
    return out;
}

// Step 1 of fused road polyline tokenizer:
// Interpolates polylines (computing pt0 heading ONLY via bit-exact at::atan2_out,
// skipping unused pt1/pt2 headings), centers position & traj_pos in-register, and
// populates metadata/masks + uncentered xy6 for bit-exact SVML cos/sin + MapKdTree match.
std::vector<torch::Tensor> interp_roads_prepacked_pt0_cpu(
        torch::Tensor px_cat,
        torch::Tensor py_cat,
        torch::Tensor offsets,
        torch::Tensor road_types,
        torch::Tensor pl_types,
        torch::Tensor center_pos,
        double distance,
        double split_distance) {
    TORCH_CHECK(px_cat.device().is_cpu() && py_cat.device().is_cpu() &&
                offsets.device().is_cpu() && road_types.device().is_cpu() &&
                pl_types.device().is_cpu() && center_pos.device().is_cpu(),
                "interp_roads_prepacked_pt0_cpu expects CPU tensors");
    TORCH_CHECK(std::isfinite(distance) && distance > 0.0,
                "distance must be finite and > 0, got ", distance);
    TORCH_CHECK(std::isfinite(split_distance) && split_distance > 0.0,
                "split_distance must be finite and > 0, got ", split_distance);
    const double ratio = split_distance / distance;
    TORCH_CHECK(std::isfinite(ratio) && ratio >= 2.0 &&
                ratio < static_cast<double>(std::numeric_limits<int64_t>::max()),
                "split_distance / distance must be finite and >= 2, got ", ratio);
    const int64_t polyline_size = static_cast<int64_t>(ratio);
    TORCH_CHECK(polyline_size >= 2, "polyline_size must be >= 2");

    auto px_c = px_cat.contiguous();
    auto py_c = py_cat.contiguous();
    auto off_c = offsets.contiguous();
    auto rt_c = road_types.contiguous();
    auto plt_c = pl_types.contiguous();
    auto cp_c = center_pos.contiguous();

    TORCH_CHECK(px_c.scalar_type() == torch::kFloat32 && py_c.scalar_type() == torch::kFloat32 &&
                cp_c.scalar_type() == torch::kFloat32,
                "px_cat, py_cat, center_pos must be float32");
    TORCH_CHECK(off_c.scalar_type() == torch::kInt64 && rt_c.scalar_type() == torch::kInt64 &&
                plt_c.scalar_type() == torch::kInt64,
                "offsets, road_types, pl_types must be int64");
    TORCH_CHECK(px_c.dim() == 1 && py_c.dim() == 1 && px_c.numel() == py_c.numel(),
                "px_cat and py_cat must be 1D tensors of equal length");
    TORCH_CHECK(off_c.dim() == 1 && off_c.size(0) >= 1, "offsets must be 1D with length >= 1");
    const int64_t num_roads = off_c.size(0) - 1;
    TORCH_CHECK(rt_c.dim() == 1 && rt_c.size(0) == num_roads, "road_types shape mismatch");
    TORCH_CHECK(plt_c.dim() == 1 && plt_c.size(0) == num_roads, "pl_types shape mismatch");
    TORCH_CHECK(cp_c.dim() == 1 && cp_c.size(0) == 2, "center_pos must have shape (2,)");

    const int64_t n_total = px_c.numel();
    const int64_t* off_ptr = off_c.data_ptr<int64_t>();
    TORCH_CHECK(off_ptr[0] >= 0 && off_ptr[0] <= n_total, "offsets[0] out of bounds");
    for (int64_t r = 0; r < num_roads; ++r) {
        const int64_t r0 = off_ptr[r];
        const int64_t r1 = off_ptr[r + 1];
        TORCH_CHECK(r0 >= 0 && r0 <= r1 && r1 <= n_total, "Invalid offsets slice");
    }

    auto make_empty = [&]() -> std::vector<torch::Tensor> {
        auto fopt = torch::TensorOptions().dtype(torch::kFloat32);
        auto iopt = torch::TensorOptions().dtype(torch::kInt64);
        auto bopt = torch::TensorOptions().dtype(torch::kBool);
        return {
            torch::empty({0, 3}, fopt),
            torch::empty({0}, fopt),
            torch::empty({0, 3, 2}, fopt),
            torch::empty({0}, iopt),
            torch::empty({0}, iopt),
            torch::empty({0, 3, 2}, fopt),
            torch::empty({0}, iopt),
            torch::empty({0}, bopt),
            torch::empty({0}, bopt),
        };
    };
    if (num_roads == 0) {
        return make_empty();
    }

    const float* px_all = px_c.data_ptr<float>();
    const float* py_all = py_c.data_ptr<float>();
    const int64_t* rt_ptr = rt_c.data_ptr<int64_t>();
    const int64_t* plt_ptr = plt_c.data_ptr<int64_t>();
    const float cpx = cp_c.data_ptr<float>()[0];
    const float cpy = cp_c.data_ptr<float>()[1];
    const double two_pi = 2.0 * M_PI;

    struct RoadTokScratch {
        std::vector<float> seglen;
        std::vector<int64_t> split_indices;
        std::vector<std::pair<int64_t, int64_t>> seg_ranges;
        std::vector<double> dist_along;
        std::vector<float> xy6;    // [M * 6]: x0,y0,x1,y1,x2,y2 (uncentered)
        std::vector<float> dx0;    // [M]
        std::vector<float> dy0;    // [M]
        std::vector<int64_t> counts; // [num_roads]
    };
    thread_local RoadTokScratch sc;
    sc.xy6.clear();
    sc.dx0.clear();
    sc.dy0.clear();
    sc.counts.resize(static_cast<size_t>(num_roads));

    int64_t total_chunks = 0;

    for (int64_t r = 0; r < num_roads; ++r) {
        const int64_t r0 = off_ptr[r];
        const int64_t r1 = off_ptr[r + 1];
        const int64_t n_pts = r1 - r0;
        if (n_pts < 2) {
            sc.counts[static_cast<size_t>(r)] = 0;
            continue;
        }
        const float* px = px_all + r0;
        const float* py = py_all + r0;
        const int64_t n_seg = n_pts - 1;

        sc.seglen.resize(static_cast<size_t>(n_seg));
        sc.split_indices.clear();
        for (int64_t j = 0; j < n_seg; ++j) {
            const float dx = px[j + 1] - px[j];
            const float dy = py[j + 1] - py[j];
            const float sl = std::sqrt(dx * dx + dy * dy);
            sc.seglen[static_cast<size_t>(j)] = sl;
            bool split = (sl > 10.0f);
            if (!split && j > 0 && sl > 3.0f) {
                const float hd_cur = std::atan2(dy, dx);
                const float hd_prev = std::atan2(py[j] - py[j - 1], px[j] - px[j - 1]);
                const float dh_f = std::fabs(hd_cur - hd_prev);
                const double dh = std::min(static_cast<double>(dh_f), two_pi - static_cast<double>(dh_f));
                if (dh > 0.1) split = true;
            }
            if (split) sc.split_indices.push_back(j);
        }

        sc.seg_ranges.clear();
        if (sc.split_indices.empty()) {
            sc.seg_ranges.emplace_back(0, n_pts);
        } else {
            int64_t start = 0;
            for (int64_t si : sc.split_indices) {
                if (si + 1 - start >= 2) sc.seg_ranges.emplace_back(start, si + 1);
                start = si + 1;
            }
            if (n_pts - start >= 2) sc.seg_ranges.emplace_back(start, n_pts);
            if (sc.seg_ranges.empty()) {
                sc.counts[static_cast<size_t>(r)] = 0;
                continue;
            }
        }

        int64_t road_chunks = 0;
        for (const auto& sr : sc.seg_ranges) {
            const int64_t s0 = sr.first;
            const int64_t s1 = sr.second;
            const int64_t len = s1 - s0;

            bool seg_finite = true;
            for (int64_t k = s0; k < s1; ++k) {
                if (!std::isfinite(px[k]) || !std::isfinite(py[k])) {
                    seg_finite = false;
                    break;
                }
            }
            if (!seg_finite) continue;

            sc.dist_along.resize(static_cast<size_t>(len));
            sc.dist_along[0] = 0.0;
            for (int64_t k = 1; k < len; ++k) {
                sc.dist_along[static_cast<size_t>(k)] =
                    sc.dist_along[static_cast<size_t>(k - 1)] + static_cast<double>(sc.seglen[static_cast<size_t>(s0 + k - 1)]);
            }
            const double total_d = sc.dist_along[static_cast<size_t>(len - 1)];
            if (!std::isfinite(total_d) || total_d < 0.01) continue;

            const double n_ar_d = std::ceil(total_d / distance);
            TORCH_CHECK(std::isfinite(n_ar_d) && n_ar_d >= 0.0 &&
                        n_ar_d < static_cast<double>(std::numeric_limits<int64_t>::max() - 1),
                        "Interpolated polyline point count overflow");
            int64_t n_strict = static_cast<int64_t>(n_ar_d);
            while (n_strict > 0 && !(static_cast<double>(n_strict - 1) * distance < total_d)) {
                --n_strict;
            }
            while (n_strict >= 2 && (total_d - static_cast<double>(n_strict - 1) * distance) < 1e-6 * distance) {
                --n_strict;
            }
            const int64_t m = n_strict + 1;
            if (m < 2) continue;

            int64_t num_full = 0;
            int64_t rem_start = 0;
            if (m >= polyline_size + 1) {
                num_full = (m - (polyline_size + 1)) / polyline_size + 1;
                rem_start = num_full * polyline_size;
            }
            const int64_t rem_len = m - rem_start;
            const int64_t seg_chunks = num_full + (rem_len >= 3 ? 1 : 0);
            if (seg_chunks == 0) continue;

            const double* da = sc.dist_along.data();
            int64_t j = 0;
            auto eval_pt = [&](int64_t t, float& ox, float& oy) {
                const double x = (t == m - 1) ? total_d : (static_cast<double>(t) * distance);
                while (j + 1 < len && da[j + 1] <= x) ++j;
                while (j > 0 && da[j] > x) --j;
                double rx, ry;
                if (j >= len - 1 || x == da[len - 1]) {
                    rx = static_cast<double>(px[s0 + len - 1]);
                    ry = static_cast<double>(py[s0 + len - 1]);
                } else if (x == da[j]) {
                    rx = static_cast<double>(px[s0 + j]);
                    ry = static_cast<double>(py[s0 + j]);
                } else {
                    const double x0 = da[j];
                    const double x1 = da[j + 1];
                    const double d_x = x1 - x0;
                    const double fx0 = static_cast<double>(px[s0 + j]);
                    const double fx1 = static_cast<double>(px[s0 + j + 1]);
                    const double fy0 = static_cast<double>(py[s0 + j]);
                    const double fy1 = static_cast<double>(py[s0 + j + 1]);
                    const double sx = (fx1 - fx0) / d_x;
                    rx = sx * (x - x0) + fx0;
                    if (std::isnan(rx)) rx = sx * (x - x1) + fx1;
                    const double sy = (fy1 - fy0) / d_x;
                    ry = sy * (x - x0) + fy0;
                    if (std::isnan(ry)) ry = sy * (x - x1) + fy1;
                }
                ox = static_cast<float>(rx);
                oy = static_cast<float>(ry);
            };

            const size_t base_c = static_cast<size_t>(total_chunks + road_chunks);
            sc.xy6.resize((base_c + static_cast<size_t>(seg_chunks)) * 6);
            sc.dx0.resize(base_c + static_cast<size_t>(seg_chunks));
            sc.dy0.resize(base_c + static_cast<size_t>(seg_chunks));
            float* dst_xy = sc.xy6.data() + base_c * 6;
            float* dst_dx0 = sc.dx0.data() + base_c;
            float* dst_dy0 = sc.dy0.data() + base_c;
            int64_t ci = 0;

            float bx = 0.0f, by = 0.0f;
            if (num_full > 0) {
                const int64_t mid_off = polyline_size / 2;
                const int64_t end_off = polyline_size;
                eval_pt(0, bx, by);
                for (int64_t k = 0; k < num_full; ++k) {
                    const int64_t b = k * polyline_size;
                    float x01, y01, mx, my, ex, ey;
                    eval_pt(b + 1, x01, y01);
                    eval_pt(b + mid_off, mx, my);
                    eval_pt(b + end_off, ex, ey);
                    float* d6 = dst_xy + ci * 6;
                    d6[0] = bx; d6[1] = by;
                    d6[2] = mx; d6[3] = my;
                    d6[4] = ex; d6[5] = ey;
                    dst_dx0[ci] = x01 - bx;
                    dst_dy0[ci] = y01 - by;
                    ++ci;
                    bx = ex;
                    by = ey;
                }
            }
            if (rem_len >= 3) {
                float x0, y0, x01, y01, mx, my, ex, ey;
                if (num_full > 0) {
                    x0 = bx; y0 = by;
                } else {
                    eval_pt(rem_start, x0, y0);
                }
                eval_pt(rem_start + 1, x01, y01);
                eval_pt(rem_start + (rem_len - 1) / 2, mx, my);
                eval_pt(rem_start + rem_len - 1, ex, ey);
                float* d6 = dst_xy + ci * 6;
                d6[0] = x0; d6[1] = y0;
                d6[2] = mx; d6[3] = my;
                d6[4] = ex; d6[5] = ey;
                dst_dx0[ci] = x01 - x0;
                dst_dy0[ci] = y01 - y0;
                ++ci;
            }
            road_chunks += seg_chunks;
        }
        sc.counts[static_cast<size_t>(r)] = road_chunks;
        total_chunks += road_chunks;
    }

    if (total_chunks == 0) {
        return make_empty();
    }

    const int64_t M = total_chunks;
    auto fopt = torch::TensorOptions().dtype(torch::kFloat32);
    auto iopt = torch::TensorOptions().dtype(torch::kInt64);
    auto bopt = torch::TensorOptions().dtype(torch::kBool);

    auto position = torch::empty({M, 3}, fopt);
    auto orientation = torch::empty({M}, fopt);
    auto raw_xy = torch::empty({M, 3, 2}, fopt);
    auto all_types = torch::empty({M}, iopt);
    auto all_pl_types = torch::empty({M}, iopt);
    auto traj_pos = torch::empty({M, 3, 2}, fopt);
    auto all_pl_indices = torch::empty({M}, iopt);
    auto pt_pred_mask = torch::empty({M}, bopt);
    auto pt_target_mask = torch::empty({M}, bopt);

    // Exact bit-for-bit Sleef at::atan2 matching interpolate_polylines_batch_cpu
    // (M ~ 2300 < PyTorch grain size -> 1.5 ms, 0 OpenMP overhead!)
    auto dy0_t = torch::from_blob(sc.dy0.data(), {M}, fopt);
    auto dx0_t = torch::from_blob(sc.dx0.data(), {M}, fopt);
    at::atan2_out(orientation, dy0_t, dx0_t);

    float* pos_p = position.data_ptr<float>();
    float* trj_p = traj_pos.data_ptr<float>();
    float* rxy_p = raw_xy.data_ptr<float>();
    const float* xy_p = sc.xy6.data();
    std::memcpy(rxy_p, xy_p, static_cast<size_t>(M) * 6 * sizeof(float));

    for (int64_t m = 0; m < M; ++m) {
        const float* s6 = xy_p + m * 6;
        const float x0c = s6[0] - cpx, y0c = s6[1] - cpy;
        pos_p[m * 3 + 0] = x0c;
        pos_p[m * 3 + 1] = y0c;
        pos_p[m * 3 + 2] = 0.0f;
        float* d6 = trj_p + m * 6;
        d6[0] = x0c;
        d6[1] = y0c;
        d6[2] = s6[2] - cpx;
        d6[3] = s6[3] - cpy;
        d6[4] = s6[4] - cpx;
        d6[5] = s6[5] - cpy;
    }

    int64_t* ty_p = all_types.data_ptr<int64_t>();
    int64_t* pty_p = all_pl_types.data_ptr<int64_t>();
    int64_t* pidx_p = all_pl_indices.data_ptr<int64_t>();
    bool* pred_p = pt_pred_mask.data_ptr<bool>();
    bool* targ_p = pt_target_mask.data_ptr<bool>();
    int64_t cur = 0;
    for (int64_t r = 0; r < num_roads; ++r) {
        const int64_t cnt = sc.counts[static_cast<size_t>(r)];
        if (cnt <= 0) continue;
        const int64_t rv = rt_ptr[r];
        const int64_t pv = plt_ptr[r];
        for (int64_t j = 0; j < cnt; ++j) {
            const int64_t idx = cur + j;
            ty_p[idx] = rv;
            pty_p[idx] = pv;
            pidx_p[idx] = r;
            pred_p[idx] = (j + 1 < cnt);
            targ_p[idx] = (j > 0);
        }
        cur += cnt;
    }

    if (sc.xy6.capacity() > 65536 * 6) {
        std::vector<float>().swap(sc.xy6);
        std::vector<float>().swap(sc.dx0);
        std::vector<float>().swap(sc.dy0);
    }

    return {position, orientation, raw_xy, all_types, all_pl_types,
            traj_pos, all_pl_indices, pt_pred_mask, pt_target_mask};
}

// ============================================================================
// Exact 8D Corner-AABB KD-Tree + Single-Pass L1-Resident rsqrt14 SIMD Scan
// - Matched-size queries (vehicles) visit ~1.9 leaves (of 16 tokens) via 64B
//   cache-line 8D corner-AABB KD-tree with 16-wide AVX-512 leaf screening.
// - Mismatched-size queries (ped/cyc) & bailouts run a single-pass L1-resident
//   32 KB rectangular-codebook rsqrt14 filter (0 d_buf writes, 0 Pass 2),
//   verifying every passing lane with exact float64 4-corner L2 (100% bit-exact).
// ============================================================================
struct MotionKdNode {
    double min_x, max_x, min_y, max_y;
    int32_t left;   // >= 0: left child; -1: leaf
    int32_t right;  // >= 0: right child; for leaf: start index
    int32_t count;  // for leaf: number of points
};

struct alignas(64) MotionKdNode8F {
    float bmin[8];  // x0,y0,x1,y1,x2,y2,x3,y3 rounded down via nextafterf
    float bmax[8];  // x0,y0,x1,y1,x2,y2,x3,y3 rounded up via nextafterf
};

struct MotionKdMeta8 {
    int32_t left;   // >= 0: left child; -1: leaf
    int32_t right;  // >= 0: right child; for leaf: leaf_tile_id
    int32_t count;  // for leaf: number of tokens (<= 16)
    int32_t pad;
};

struct MotionKdTree {
    int64_t K = 0;
    int64_t K_pad = 0;
    int64_t handle = 0;
    double max_abs_coord = 0.0;
    double min_L_sq = std::numeric_limits<double>::infinity();
    double max_L_sq = 0.0;
    double min_W_sq = std::numeric_limits<double>::infinity();
    double max_W_sq = 0.0;
    bool is_rect = false;
    bool has_nonfinite = false;
    bool cb_sum_valid = true;
    float rect_ratio = 0.0f;
    double max_rect_err = 0.0;
    int64_t zero_motion_k = -1;
    Hash128 hash = {0, 0};
    // Legacy 2D centroid tree (scalar fallback)
    std::vector<MotionKdNode> nodes;
    std::vector<double> cb_raw;   // [K * 8] immutable original-order snapshot
    std::vector<double> cb_ord;   // [K * 8] leaf-ordered corners
    std::vector<double> csx;      // [K] leaf-ordered sum_x
    std::vector<double> csy;      // [K] leaf-ordered sum_y
    std::vector<int64_t> orig;    // [K]
    // 8D Corner-AABB KD-Tree (LEAF_MAX = 16, padded 16-wide leaf tiles)
    std::vector<MotionKdNode8F> nodes8f;
    std::vector<MotionKdMeta8> meta8;
    std::vector<float> leaf8_tiles_f32; // [num_leaves * 8 * 16]
    std::vector<int64_t> leaf8_orig;    // [num_leaves * 16]
    // Original-order SoA (double for exact verification) + interleaved 16-wide tiles
    std::vector<double> soa_x0, soa_y0, soa_x1, soa_y1;
    std::vector<double> soa_x2, soa_y2, soa_x3, soa_y3;
    std::vector<float> soa_x0_f, soa_y0_f, soa_x1_f, soa_y1_f;
    std::vector<float> soa_x2_f, soa_y2_f, soa_x3_f, soa_y3_f;
    std::vector<float> rect_tiles_f32;  // [(K_pad/16) * 4 * 16]: cx, cy, hx, hy (32 KB for K=2048!)
    std::vector<float> scan_tiles_f32;  // [(K_pad/16) * 8 * 16]: interleaved 8 corners
};

static std::mutex g_motion_kd_mutex;
// Transient LRU cache for match_tokens_step_cpu (never evicts prepared handles).
static std::vector<std::shared_ptr<const MotionKdTree>> g_motion_kd_cache;
// Dedicated LRU cache for handles returned by prepare_motion_codebook_cpu (>= Python's 32-entry cache).
static std::vector<std::shared_ptr<const MotionKdTree>> g_motion_kd_prepared;
static constexpr size_t kMotionKdTransientMax = 16;
static constexpr size_t kMotionKdPreparedMax = 64;
static int64_t g_motion_kd_next_handle = 1;

static void _lru_promote_motion_kd(
        std::vector<std::shared_ptr<const MotionKdTree>>& vec, size_t idx) {
    if (idx + 1 < vec.size()) {
        auto item = std::move(vec[idx]);
        vec.erase(vec.begin() + static_cast<std::ptrdiff_t>(idx));
        vec.push_back(std::move(item));
    }
}

static void _lru_insert_motion_kd(
        std::vector<std::shared_ptr<const MotionKdTree>>& vec,
        size_t cap,
        const std::shared_ptr<const MotionKdTree>& tree) {
    for (size_t i = 0; i < vec.size(); ++i) {
        if (vec[i]->handle == tree->handle) {
            _lru_promote_motion_kd(vec, i);
            return;
        }
    }
    if (vec.size() >= cap) {
        vec.erase(vec.begin());
    }
    vec.push_back(tree);
}

static std::shared_ptr<const MotionKdTree> get_motion_kd_by_handle(int64_t handle, int64_t K) {
    if (handle <= 0) return nullptr;
    struct TlEntry {
        int64_t handle = 0;
        std::shared_ptr<const MotionKdTree> tree;
    };
    thread_local TlEntry tl_cache[4];
    thread_local int tl_next = 0;
    for (int i = 0; i < 4; ++i) {
        if (tl_cache[i].handle == handle && tl_cache[i].tree) {
            if (K < 0 || tl_cache[i].tree->K == K) {
                return tl_cache[i].tree;
            }
            return nullptr;
        }
    }
    std::shared_ptr<const MotionKdTree> found;
    {
        std::lock_guard<std::mutex> lk(g_motion_kd_mutex);
        for (size_t i = 0; i < g_motion_kd_prepared.size(); ++i) {
            if (g_motion_kd_prepared[i]->handle == handle) {
                found = g_motion_kd_prepared[i];
                _lru_promote_motion_kd(g_motion_kd_prepared, i);
                break;
            }
        }
        if (!found) {
            for (size_t i = 0; i < g_motion_kd_cache.size(); ++i) {
                if (g_motion_kd_cache[i]->handle == handle) {
                    found = g_motion_kd_cache[i];
                    _lru_promote_motion_kd(g_motion_kd_cache, i);
                    break;
                }
            }
        }
    }
    if (!found) return nullptr;
    tl_cache[tl_next] = {handle, found};
    tl_next = (tl_next + 1) & 3;
    return (K < 0 || found->K == K) ? found : nullptr;
}

static std::shared_ptr<const MotionKdTree> get_or_build_motion_kd(
        const double* cb_ptr, const double* cbs_ptr, int64_t K, bool prepared = false) {
    Hash128 h = bbx_hash128_bytes(cb_ptr, static_cast<size_t>(K) * 8 * sizeof(double));
    h = bbx_hash128_bytes(cbs_ptr, static_cast<size_t>(K) * 2 * sizeof(double), h);
    {
        std::lock_guard<std::mutex> lk(g_motion_kd_mutex);
        for (size_t i = 0; i < g_motion_kd_prepared.size(); ++i) {
            if (g_motion_kd_prepared[i]->K == K && g_motion_kd_prepared[i]->hash == h) {
                auto hit = g_motion_kd_prepared[i];
                _lru_promote_motion_kd(g_motion_kd_prepared, i);
                return hit;
            }
        }
        for (size_t i = 0; i < g_motion_kd_cache.size(); ++i) {
            if (g_motion_kd_cache[i]->K == K && g_motion_kd_cache[i]->hash == h) {
                auto hit = g_motion_kd_cache[i];
                _lru_promote_motion_kd(g_motion_kd_cache, i);
                if (prepared) {
                    _lru_insert_motion_kd(g_motion_kd_prepared, kMotionKdPreparedMax, hit);
                }
                return hit;
            }
        }
    }

    auto tree = std::make_shared<MotionKdTree>();
    tree->K = K;
    const int64_t K_pad = (K + 15) & ~static_cast<int64_t>(15);
    tree->K_pad = K_pad;
    tree->hash = h;
    tree->cb_raw.assign(cb_ptr, cb_ptr + static_cast<size_t>(K) * 8);

    // Populate original-order SoA arrays (padding lanes set to huge finite values)
    constexpr double kPadCoord = 1e100;
    constexpr float kPadCoordF = 1e15f;
    tree->soa_x0.assign(static_cast<size_t>(K_pad), kPadCoord);
    tree->soa_y0.assign(static_cast<size_t>(K_pad), kPadCoord);
    tree->soa_x1.assign(static_cast<size_t>(K_pad), kPadCoord);
    tree->soa_y1.assign(static_cast<size_t>(K_pad), kPadCoord);
    tree->soa_x2.assign(static_cast<size_t>(K_pad), kPadCoord);
    tree->soa_y2.assign(static_cast<size_t>(K_pad), kPadCoord);
    tree->soa_x3.assign(static_cast<size_t>(K_pad), kPadCoord);
    tree->soa_y3.assign(static_cast<size_t>(K_pad), kPadCoord);
    tree->soa_x0_f.assign(static_cast<size_t>(K_pad), kPadCoordF);
    tree->soa_y0_f.assign(static_cast<size_t>(K_pad), kPadCoordF);
    tree->soa_x1_f.assign(static_cast<size_t>(K_pad), kPadCoordF);
    tree->soa_y1_f.assign(static_cast<size_t>(K_pad), kPadCoordF);
    tree->soa_x2_f.assign(static_cast<size_t>(K_pad), kPadCoordF);
    tree->soa_y2_f.assign(static_cast<size_t>(K_pad), kPadCoordF);
    tree->soa_x3_f.assign(static_cast<size_t>(K_pad), kPadCoordF);
    tree->soa_y3_f.assign(static_cast<size_t>(K_pad), kPadCoordF);

    const size_t n_tiles = static_cast<size_t>(K_pad / 16);
    tree->scan_tiles_f32.assign(n_tiles * 8 * 16, kPadCoordF);
    double max_abs = 0.0;
    double min_L_sq = std::numeric_limits<double>::infinity();
    double max_L_sq = 0.0;
    double min_W_sq = std::numeric_limits<double>::infinity();
    double max_W_sq = 0.0;
    bool has_nonfinite = false;
    bool cb_sum_valid = true;
    for (int64_t k = 0; k < K; ++k) {
        const double* c = cb_ptr + k * 8;
        double sum_x = 0.0, sum_y = 0.0, abs_x = 0.0, abs_y = 0.0;
        for (int j = 0; j < 8; ++j) {
            const double a = std::fabs(c[j]);
            if (!std::isfinite(a)) {
                has_nonfinite = true;
                max_abs = 1e30;
            } else if (a > max_abs) {
                max_abs = a;
            }
        }
        for (int j = 0; j < 4; ++j) {
            sum_x += c[j * 2 + 0];
            sum_y += c[j * 2 + 1];
            abs_x += std::fabs(c[j * 2 + 0]);
            abs_y += std::fabs(c[j * 2 + 1]);
        }
        const double sx_in = cbs_ptr[k * 2 + 0];
        const double sy_in = cbs_ptr[k * 2 + 1];
        if (!std::isfinite(sx_in) || !std::isfinite(sy_in)) {
            has_nonfinite = true;
            cb_sum_valid = false;
        } else if (std::fabs(sx_in - sum_x) > 1e-7 * (1.0 + abs_x) ||
                   std::fabs(sy_in - sum_y) > 1e-7 * (1.0 + abs_y)) {
            cb_sum_valid = false;
        }
        const double lx = c[0] - c[6], ly = c[1] - c[7];
        const double wx = c[0] - c[2], wy = c[1] - c[3];
        const double l2 = lx * lx + ly * ly;
        const double w2 = wx * wx + wy * wy;
        if (l2 < min_L_sq) min_L_sq = l2;
        if (l2 > max_L_sq) max_L_sq = l2;
        if (w2 < min_W_sq) min_W_sq = w2;
        if (w2 > max_W_sq) max_W_sq = w2;
        tree->soa_x0[k] = c[0]; tree->soa_y0[k] = c[1];
        tree->soa_x1[k] = c[2]; tree->soa_y1[k] = c[3];
        tree->soa_x2[k] = c[4]; tree->soa_y2[k] = c[5];
        tree->soa_x3[k] = c[6]; tree->soa_y3[k] = c[7];
        const float fx0 = static_cast<float>(c[0]), fy0 = static_cast<float>(c[1]);
        const float fx1 = static_cast<float>(c[2]), fy1 = static_cast<float>(c[3]);
        const float fx2 = static_cast<float>(c[4]), fy2 = static_cast<float>(c[5]);
        const float fx3 = static_cast<float>(c[6]), fy3 = static_cast<float>(c[7]);
        tree->soa_x0_f[k] = fx0; tree->soa_y0_f[k] = fy0;
        tree->soa_x1_f[k] = fx1; tree->soa_y1_f[k] = fy1;
        tree->soa_x2_f[k] = fx2; tree->soa_y2_f[k] = fy2;
        tree->soa_x3_f[k] = fx3; tree->soa_y3_f[k] = fy3;
        const size_t ti = static_cast<size_t>(k >> 4);
        const size_t lane = static_cast<size_t>(k & 15);
        float* st = tree->scan_tiles_f32.data() + ti * 128;
        st[0 * 16 + lane] = fx0; st[1 * 16 + lane] = fy0;
        st[2 * 16 + lane] = fx1; st[3 * 16 + lane] = fy1;
        st[4 * 16 + lane] = fx2; st[5 * 16 + lane] = fy2;
        st[6 * 16 + lane] = fx3; st[7 * 16 + lane] = fy3;
    }
    tree->max_abs_coord = max_abs;
    tree->min_L_sq = min_L_sq;
    tree->max_L_sq = max_L_sq;
    tree->min_W_sq = min_W_sq;
    tree->max_W_sq = max_W_sq;
    tree->has_nonfinite = has_nonfinite;
    tree->cb_sum_valid = cb_sum_valid;

    // Precompute best token for canonical stationary vehicle box (4.8 x 2.0 centered at origin)
    // to seed step_idx == 0 KD-tree / center-pruned scan queries for all agent types (veh/ped/cyc).
    if (K > 0) {
        constexpr double zx[4] = {2.4, 2.4, -2.4, -2.4};
        constexpr double zy[4] = {1.0, -1.0, -1.0, 1.0};
        double best_zd = std::numeric_limits<double>::infinity();
        int64_t best_zk = 0;
        for (int64_t k = 0; k < K; ++k) {
            const double* c = cb_ptr + k * 8;
            double d = 0.0;
            for (int j = 0; j < 4; ++j) {
                const double dx = zx[j] - c[j * 2 + 0];
                const double dy = zy[j] - c[j * 2 + 1];
                d += std::sqrt(dx * dx + dy * dy);
            }
            if (d < best_zd) {
                best_zd = d;
                best_zk = k;
            }
        }
        tree->zero_motion_k = best_zk;
    }

    // Verify rectangular codebook geometry for compact 32 KB L1-resident (cx, cy, hx, hy) scan
    if (K > 0 && min_L_sq > 1e-6 && max_abs < 1e4) {
        const double* c0 = cb_ptr;
        const double lx0 = c0[0] - c0[6], ly0 = c0[1] - c0[7];
        const double wx0 = c0[0] - c0[2], wy0 = c0[1] - c0[3];
        const double r_d = std::sqrt((wx0 * wx0 + wy0 * wy0) / (lx0 * lx0 + ly0 * ly0));
        const float r_f = static_cast<float>(r_d);
        double max_err = 0.0;
        tree->rect_tiles_f32.assign(n_tiles * 4 * 16, 0.0f);
        for (size_t ti = 0; ti < n_tiles; ++ti) {
            float* rt = tree->rect_tiles_f32.data() + ti * 64;
            for (size_t lane = 0; lane < 16; ++lane) {
                rt[0 * 16 + lane] = kPadCoordF;
                rt[1 * 16 + lane] = kPadCoordF;
                rt[2 * 16 + lane] = 0.0f;
                rt[3 * 16 + lane] = 0.0f;
            }
        }
        for (int64_t k = 0; k < K; ++k) {
            const double* c = cb_ptr + k * 8;
            const float cx = static_cast<float>(0.25 * (c[0] + c[2] + c[4] + c[6]));
            const float cy = static_cast<float>(0.25 * (c[1] + c[3] + c[5] + c[7]));
            const float hx = static_cast<float>(0.25 * ((c[0] + c[2]) - (c[4] + c[6])));
            const float hy = static_cast<float>(0.25 * ((c[1] + c[3]) - (c[5] + c[7])));
            const float wx = r_f * hy;
            const float wy = r_f * hx;
            const double rx[4] = {
                static_cast<double>(cx + (hx - wx)),
                static_cast<double>(cx + (hx + wx)),
                static_cast<double>(cx - (hx - wx)),
                static_cast<double>(cx - (hx + wx)),
            };
            const double ry[4] = {
                static_cast<double>(cy + (hy + wy)),
                static_cast<double>(cy + (hy - wy)),
                static_cast<double>(cy - (hy + wy)),
                static_cast<double>(cy - (hy - wy)),
            };
            for (int j = 0; j < 4; ++j) {
                const double ex = std::fabs(rx[j] - c[j * 2 + 0]);
                const double ey = std::fabs(ry[j] - c[j * 2 + 1]);
                const double e = std::sqrt(ex * ex + ey * ey);
                if (e > max_err || !std::isfinite(e)) max_err = std::isfinite(e) ? e : 1.0;
            }
            const size_t ti = static_cast<size_t>(k >> 4);
            const size_t lane = static_cast<size_t>(k & 15);
            float* rt = tree->rect_tiles_f32.data() + ti * 64;
            rt[0 * 16 + lane] = cx;
            rt[1 * 16 + lane] = cy;
            rt[2 * 16 + lane] = hx;
            rt[3 * 16 + lane] = hy;
        }
        if (max_err < 1e-4) {
            tree->is_rect = true;
            tree->rect_ratio = r_f;
            tree->max_rect_err = max_err;
        } else {
            tree->rect_tiles_f32.clear();
        }
    }

    // Build 8D Corner-AABB KD-Tree (LEAF_MAX = 16)
    {
        std::vector<int64_t> perm8(static_cast<size_t>(K));
        std::iota(perm8.begin(), perm8.end(), 0);
        tree->nodes8f.reserve(static_cast<size_t>(K) / 8 + 16);
        tree->meta8.reserve(static_cast<size_t>(K) / 8 + 16);
        constexpr int64_t LEAF8_MAX = 16;
        auto build8 = [&](auto& self, int64_t lo, int64_t hi) -> int32_t {
            const int32_t nid = static_cast<int32_t>(tree->nodes8f.size());
            tree->nodes8f.emplace_back();
            tree->meta8.emplace_back();
            double bmin[8], bmax[8];
            const double* p0 = cb_ptr + perm8[lo] * 8;
            for (int d = 0; d < 8; ++d) bmin[d] = bmax[d] = p0[d];
            for (int64_t i = lo + 1; i < hi; ++i) {
                const double* pi = cb_ptr + perm8[i] * 8;
                for (int d = 0; d < 8; ++d) {
                    if (pi[d] < bmin[d]) bmin[d] = pi[d];
                    if (pi[d] > bmax[d]) bmax[d] = pi[d];
                }
            }
            int best_axis = 0;
            double best_span = bmax[0] - bmin[0];
            for (int d = 1; d < 8; ++d) {
                const double sp = bmax[d] - bmin[d];
                if (sp > best_span) {
                    best_span = sp;
                    best_axis = d;
                }
            }
            MotionKdNode8F ndf;
            for (int d = 0; d < 8; ++d) {
                ndf.bmin[d] = bbx_f32_down(bmin[d]);
                ndf.bmax[d] = bbx_f32_up(bmax[d]);
            }
            tree->nodes8f[nid] = ndf;
            if (hi - lo <= LEAF8_MAX) {
                const int32_t leaf_id = static_cast<int32_t>(tree->leaf8_orig.size() / 16);
                const size_t old_t = tree->leaf8_tiles_f32.size();
                tree->leaf8_tiles_f32.resize(old_t + 8 * 16, kPadCoordF);
                const size_t old_o = tree->leaf8_orig.size();
                tree->leaf8_orig.resize(old_o + 16, 0);
                float* lt = tree->leaf8_tiles_f32.data() + old_t;
                int64_t* lo_p = tree->leaf8_orig.data() + old_o;
                const int32_t cnt = static_cast<int32_t>(hi - lo);
                for (int32_t j = 0; j < cnt; ++j) {
                    const int64_t ok = perm8[lo + j];
                    lo_p[j] = ok;
                    const double* c = cb_ptr + ok * 8;
                    for (int d = 0; d < 8; ++d) {
                        lt[d * 16 + j] = static_cast<float>(c[d]);
                    }
                }
                tree->meta8[nid] = {-1, leaf_id, cnt, 0};
                return nid;
            }
            const int64_t mid = lo + (hi - lo) / 2;
            std::nth_element(perm8.begin() + lo, perm8.begin() + mid, perm8.begin() + hi,
                [&](int64_t a, int64_t b) { return bbx_nan_safe_lt_f64(cb_ptr[a * 8 + best_axis], cb_ptr[b * 8 + best_axis]); });
            const int32_t lc = self(self, lo, mid);
            const int32_t rc = self(self, mid, hi);
            tree->meta8[nid] = {lc, rc, 0, 0};
            return nid;
        };
        if (K > 0) build8(build8, 0, K);
    }

    // Legacy 2D centroid tree (used only on scalar / non-SIMD fallback)
    std::vector<int64_t> perm(static_cast<size_t>(K));
    std::iota(perm.begin(), perm.end(), 0);
    tree->nodes.reserve(static_cast<size_t>(K) / 4 + 16);
    tree->cb_ord.resize(static_cast<size_t>(K) * 8);
    tree->csx.resize(static_cast<size_t>(K));
    tree->csy.resize(static_cast<size_t>(K));
    tree->orig.resize(static_cast<size_t>(K));

    constexpr int64_t LEAF_MAX = 16;
    auto build = [&](auto& self, int64_t lo, int64_t hi) -> int32_t {
        const int32_t nid = static_cast<int32_t>(tree->nodes.size());
        tree->nodes.emplace_back();
        double min_x = cbs_ptr[perm[lo] * 2 + 0], max_x = min_x;
        double min_y = cbs_ptr[perm[lo] * 2 + 1], max_y = min_y;
        for (int64_t i = lo + 1; i < hi; ++i) {
            const double x = cbs_ptr[perm[i] * 2 + 0];
            const double y = cbs_ptr[perm[i] * 2 + 1];
            if (x < min_x) min_x = x;
            if (x > max_x) max_x = x;
            if (y < min_y) min_y = y;
            if (y > max_y) max_y = y;
        }
        const double sp_x = max_x - min_x;
        const double sp_y = max_y - min_y;
        if (hi - lo <= LEAF_MAX || (!(sp_x > 0.0) && !(sp_y > 0.0))) {
            MotionKdNode& nd = tree->nodes[nid];
            nd.min_x = min_x; nd.max_x = max_x;
            nd.min_y = min_y; nd.max_y = max_y;
            nd.left = -1;
            nd.right = static_cast<int32_t>(lo);
            nd.count = static_cast<int32_t>(hi - lo);
            return nid;
        }
        const int axis = (sp_x >= sp_y) ? 0 : 1;
        const int64_t mid = lo + (hi - lo) / 2;
        std::nth_element(perm.begin() + lo, perm.begin() + mid, perm.begin() + hi,
            [&](int64_t a, int64_t b) { return bbx_nan_safe_lt_f64(cbs_ptr[a * 2 + axis], cbs_ptr[b * 2 + axis]); });
        const int32_t lc = self(self, lo, mid);
        const int32_t rc = self(self, mid, hi);
        MotionKdNode& nd = tree->nodes[nid];
        nd.min_x = min_x; nd.max_x = max_x;
        nd.min_y = min_y; nd.max_y = max_y;
        nd.left = lc;
        nd.right = rc;
        nd.count = 0;
        return nid;
    };
    build(build, 0, K);

    for (int64_t i = 0; i < K; ++i) {
        const int64_t ok = perm[i];
        tree->orig[i] = ok;
        tree->csx[i] = cbs_ptr[ok * 2 + 0];
        tree->csy[i] = cbs_ptr[ok * 2 + 1];
        std::memcpy(tree->cb_ord.data() + i * 8, cb_ptr + ok * 8, 8 * sizeof(double));
    }

    {
        std::lock_guard<std::mutex> lk(g_motion_kd_mutex);
        for (size_t i = 0; i < g_motion_kd_prepared.size(); ++i) {
            if (g_motion_kd_prepared[i]->K == K && g_motion_kd_prepared[i]->hash == h) {
                auto hit = g_motion_kd_prepared[i];
                _lru_promote_motion_kd(g_motion_kd_prepared, i);
                return hit;
            }
        }
        for (size_t i = 0; i < g_motion_kd_cache.size(); ++i) {
            if (g_motion_kd_cache[i]->K == K && g_motion_kd_cache[i]->hash == h) {
                auto hit = g_motion_kd_cache[i];
                _lru_promote_motion_kd(g_motion_kd_cache, i);
                if (prepared) {
                    _lru_insert_motion_kd(g_motion_kd_prepared, kMotionKdPreparedMax, hit);
                }
                return hit;
            }
        }
        tree->handle = g_motion_kd_next_handle++;
        if (prepared) {
            _lru_insert_motion_kd(g_motion_kd_prepared, kMotionKdPreparedMax, tree);
        } else {
            _lru_insert_motion_kd(g_motion_kd_cache, kMotionKdTransientMax, tree);
        }
    }
    return tree;
}

int64_t prepare_motion_codebook_cpu(torch::Tensor cb, torch::Tensor cb_sum) {
    TORCH_CHECK(cb.device().is_cpu() && cb_sum.device().is_cpu(),
                "prepare_motion_codebook_cpu expects CPU tensors");
    auto cbc = cb.contiguous();
    auto cbs = cb_sum.contiguous();
    TORCH_CHECK(cbc.scalar_type() == torch::kFloat64 && cbs.scalar_type() == torch::kFloat64,
                "prepare_motion_codebook_cpu expects float64 tensors");
    const bool cb_ok = (cbc.dim() == 3 && cbc.size(1) == 4 && cbc.size(2) == 2) ||
                       (cbc.dim() == 2 && cbc.size(1) == 8);
    TORCH_CHECK(cb_ok, "cb must have shape (K, 4, 2) or (K, 8), got ", cbc.sizes());
    const int64_t K = cbc.size(0);
    TORCH_CHECK(K > 0, "cb must be non-empty");
    TORCH_CHECK(cbs.dim() == 2 && cbs.size(0) == K && cbs.size(1) == 2,
                "cb_sum must have shape (K, 2), got ", cbs.sizes());
    auto tree = get_or_build_motion_kd(cbc.data_ptr<double>(), cbs.data_ptr<double>(), K, /*prepared=*/true);
    return tree->handle;
}

static inline double motion_box_dist_sq(double qsx, double qsy, const MotionKdNode& nd) {
    double dx = 0.0, dy = 0.0;
    if (qsx < nd.min_x) dx = nd.min_x - qsx;
    else if (qsx > nd.max_x) dx = qsx - nd.max_x;
    if (qsy < nd.min_y) dy = nd.min_y - qsy;
    else if (qsy > nd.max_y) dy = qsy - nd.max_y;
    return dx * dx + dy * dy;
}

BBX_NO_FMA static inline double motion_exact_dist_k(
        double qx0, double qy0, double qx1, double qy1,
        double qx2, double qy2, double qx3, double qy3,
        const MotionKdTree& tree, int64_t k) {
    const double* ck = tree.cb_raw.data() + k * 8;
    const double dx0 = qx0 - ck[0], dy0 = qy0 - ck[1];
    const double dx1 = qx1 - ck[2], dy1 = qy1 - ck[3];
    const double dx2 = qx2 - ck[4], dy2 = qy2 - ck[5];
    const double dx3 = qx3 - ck[6], dy3 = qy3 - ck[7];
    return ((std::sqrt(dx0 * dx0 + dy0 * dy0)
           + std::sqrt(dx1 * dx1 + dy1 * dy1))
           + std::sqrt(dx2 * dx2 + dy2 * dy2))
           + std::sqrt(dx3 * dx3 + dy3 * dy3);
}

BBX_NO_FMA static int64_t motion_scan_scalar(
        double qx0, double qy0, double qx1, double qy1,
        double qx2, double qy2, double qx3, double qy3,
        const MotionKdTree& tree,
        double best_d, int64_t best_k) {
    const int64_t K = tree.K;
    for (int64_t k = 0; k < K; ++k) {
        const double d = motion_exact_dist_k(qx0, qy0, qx1, qy1, qx2, qy2, qx3, qy3, tree, k);
        if (d < best_d || (d == best_d && k < best_k)) {
            best_d = d;
            best_k = k;
        }
    }
    return best_k;
}

#if BBX_HAVE_X86_SIMD
static inline bool bbx_cpu_has_avx512f_avx2_fma() {
    static const bool has = (__builtin_cpu_supports("avx512f") != 0 &&
                             __builtin_cpu_supports("avx2") != 0 &&
                             __builtin_cpu_supports("fma") != 0);
    return has;
}

// Zero-call, zero-branch, zero-ZMM-spill Pass 1 L1-resident AVX-512 rsqrt14 scan.
// Streams 32 KB rectangular codebook (fits 100% in L1D!), writes 8 KB L1-hot d_buf,
// returns global float32 minimum for ultra-tight Pass 2 exact float64 verification.
__attribute__((target("avx512f,avx2,fma"))) static float motion_scan_pass1_rect_avx512_fma(
        float qx0, float qy0, float qx1, float qy1,
        float qx2, float qy2, float qx3, float qy3,
        const MotionKdTree& tree,
        float* __restrict__ d_buf) {
    const __m512 vqx0 = _mm512_set1_ps(qx0), vqy0 = _mm512_set1_ps(qy0);
    const __m512 vqx1 = _mm512_set1_ps(qx1), vqy1 = _mm512_set1_ps(qy1);
    const __m512 vqx2 = _mm512_set1_ps(qx2), vqy2 = _mm512_set1_ps(qy2);
    const __m512 vqx3 = _mm512_set1_ps(qx3), vqy3 = _mm512_set1_ps(qy3);
    const __m512 vmin_s = _mm512_set1_ps(1e-30f);
    __m512 vmin = _mm512_set1_ps(std::numeric_limits<float>::infinity());
    const int64_t n_tiles = tree.K_pad / 16;

    if (tree.is_rect) {
        const float* rt_base = tree.rect_tiles_f32.data();
        const __m512 vr = _mm512_set1_ps(tree.rect_ratio);
        __m512 vmin1 = vmin;
        int64_t ti = 0;
        for (; ti + 1 < n_tiles; ti += 2) {
            const float* rt0 = rt_base + ti * 64;
            const float* rt1 = rt0 + 64;

            const __m512 vcx0 = _mm512_loadu_ps(rt0 + 0);
            const __m512 vcy0 = _mm512_loadu_ps(rt0 + 16);
            const __m512 vhx0 = _mm512_loadu_ps(rt0 + 32);
            const __m512 vhy0 = _mm512_loadu_ps(rt0 + 48);
            const __m512 vwx0 = _mm512_mul_ps(vr, vhy0);
            const __m512 vwy0 = _mm512_mul_ps(vr, vhx0);
            const __m512 amx0 = _mm512_sub_ps(vhx0, vwx0);
            const __m512 apx0 = _mm512_add_ps(vhx0, vwx0);
            const __m512 amy0 = _mm512_sub_ps(vhy0, vwy0);
            const __m512 apy0 = _mm512_add_ps(vhy0, vwy0);

            const __m512 dx00 = _mm512_sub_ps(_mm512_sub_ps(vqx0, vcx0), amx0);
            const __m512 dy00 = _mm512_sub_ps(_mm512_sub_ps(vqy0, vcy0), apy0);
            const __m512 dx01 = _mm512_sub_ps(_mm512_sub_ps(vqx1, vcx0), apx0);
            const __m512 dy01 = _mm512_sub_ps(_mm512_sub_ps(vqy1, vcy0), amy0);
            const __m512 dx02 = _mm512_add_ps(_mm512_sub_ps(vqx2, vcx0), amx0);
            const __m512 dy02 = _mm512_add_ps(_mm512_sub_ps(vqy2, vcy0), apy0);
            const __m512 dx03 = _mm512_add_ps(_mm512_sub_ps(vqx3, vcx0), apx0);
            const __m512 dy03 = _mm512_add_ps(_mm512_sub_ps(vqy3, vcy0), amy0);

            const __m512 s00 = _mm512_max_ps(_mm512_fmadd_ps(dx00, dx00, _mm512_mul_ps(dy00, dy00)), vmin_s);
            const __m512 s01 = _mm512_max_ps(_mm512_fmadd_ps(dx01, dx01, _mm512_mul_ps(dy01, dy01)), vmin_s);
            const __m512 s02 = _mm512_max_ps(_mm512_fmadd_ps(dx02, dx02, _mm512_mul_ps(dy02, dy02)), vmin_s);
            const __m512 s03 = _mm512_max_ps(_mm512_fmadd_ps(dx03, dx03, _mm512_mul_ps(dy03, dy03)), vmin_s);

            const __m512 vcx1 = _mm512_loadu_ps(rt1 + 0);
            const __m512 vcy1 = _mm512_loadu_ps(rt1 + 16);
            const __m512 vhx1 = _mm512_loadu_ps(rt1 + 32);
            const __m512 vhy1 = _mm512_loadu_ps(rt1 + 48);
            const __m512 vwx1 = _mm512_mul_ps(vr, vhy1);
            const __m512 vwy1 = _mm512_mul_ps(vr, vhx1);
            const __m512 amx1 = _mm512_sub_ps(vhx1, vwx1);
            const __m512 apx1 = _mm512_add_ps(vhx1, vwx1);
            const __m512 amy1 = _mm512_sub_ps(vhy1, vwy1);
            const __m512 apy1 = _mm512_add_ps(vhy1, vwy1);

            const __m512 d_approx0 = _mm512_add_ps(
                _mm512_fmadd_ps(s00, _mm512_rsqrt14_ps(s00), _mm512_mul_ps(s01, _mm512_rsqrt14_ps(s01))),
                _mm512_fmadd_ps(s02, _mm512_rsqrt14_ps(s02), _mm512_mul_ps(s03, _mm512_rsqrt14_ps(s03))));
            _mm512_storeu_ps(d_buf + ti * 16, d_approx0);
            vmin = _mm512_min_ps(vmin, d_approx0);

            const __m512 dx10 = _mm512_sub_ps(_mm512_sub_ps(vqx0, vcx1), amx1);
            const __m512 dy10 = _mm512_sub_ps(_mm512_sub_ps(vqy0, vcy1), apy1);
            const __m512 dx11 = _mm512_sub_ps(_mm512_sub_ps(vqx1, vcx1), apx1);
            const __m512 dy11 = _mm512_sub_ps(_mm512_sub_ps(vqy1, vcy1), amy1);
            const __m512 dx12 = _mm512_add_ps(_mm512_sub_ps(vqx2, vcx1), amx1);
            const __m512 dy12 = _mm512_add_ps(_mm512_sub_ps(vqy2, vcy1), apy1);
            const __m512 dx13 = _mm512_add_ps(_mm512_sub_ps(vqx3, vcx1), apx1);
            const __m512 dy13 = _mm512_add_ps(_mm512_sub_ps(vqy3, vcy1), amy1);

            const __m512 s10 = _mm512_max_ps(_mm512_fmadd_ps(dx10, dx10, _mm512_mul_ps(dy10, dy10)), vmin_s);
            const __m512 s11 = _mm512_max_ps(_mm512_fmadd_ps(dx11, dx11, _mm512_mul_ps(dy11, dy11)), vmin_s);
            const __m512 s12 = _mm512_max_ps(_mm512_fmadd_ps(dx12, dx12, _mm512_mul_ps(dy12, dy12)), vmin_s);
            const __m512 s13 = _mm512_max_ps(_mm512_fmadd_ps(dx13, dx13, _mm512_mul_ps(dy13, dy13)), vmin_s);

            const __m512 d_approx1 = _mm512_add_ps(
                _mm512_fmadd_ps(s10, _mm512_rsqrt14_ps(s10), _mm512_mul_ps(s11, _mm512_rsqrt14_ps(s11))),
                _mm512_fmadd_ps(s12, _mm512_rsqrt14_ps(s12), _mm512_mul_ps(s13, _mm512_rsqrt14_ps(s13))));
            _mm512_storeu_ps(d_buf + (ti + 1) * 16, d_approx1);
            vmin1 = _mm512_min_ps(vmin1, d_approx1);
        }
        for (; ti < n_tiles; ++ti) {
            const float* rt = rt_base + ti * 64;
            const __m512 vcx = _mm512_loadu_ps(rt + 0);
            const __m512 vcy = _mm512_loadu_ps(rt + 16);
            const __m512 vhx = _mm512_loadu_ps(rt + 32);
            const __m512 vhy = _mm512_loadu_ps(rt + 48);
            const __m512 vwx = _mm512_mul_ps(vr, vhy);
            const __m512 vwy = _mm512_mul_ps(vr, vhx);
            const __m512 amx = _mm512_sub_ps(vhx, vwx);
            const __m512 apx = _mm512_add_ps(vhx, vwx);
            const __m512 amy = _mm512_sub_ps(vhy, vwy);
            const __m512 apy = _mm512_add_ps(vhy, vwy);

            const __m512 dx0 = _mm512_sub_ps(_mm512_sub_ps(vqx0, vcx), amx);
            const __m512 dy0 = _mm512_sub_ps(_mm512_sub_ps(vqy0, vcy), apy);
            const __m512 dx1 = _mm512_sub_ps(_mm512_sub_ps(vqx1, vcx), apx);
            const __m512 dy1 = _mm512_sub_ps(_mm512_sub_ps(vqy1, vcy), amy);
            const __m512 dx2 = _mm512_add_ps(_mm512_sub_ps(vqx2, vcx), amx);
            const __m512 dy2 = _mm512_add_ps(_mm512_sub_ps(vqy2, vcy), apy);
            const __m512 dx3 = _mm512_add_ps(_mm512_sub_ps(vqx3, vcx), apx);
            const __m512 dy3 = _mm512_add_ps(_mm512_sub_ps(vqy3, vcy), amy);

            const __m512 s0 = _mm512_max_ps(_mm512_fmadd_ps(dx0, dx0, _mm512_mul_ps(dy0, dy0)), vmin_s);
            const __m512 s1 = _mm512_max_ps(_mm512_fmadd_ps(dx1, dx1, _mm512_mul_ps(dy1, dy1)), vmin_s);
            const __m512 s2 = _mm512_max_ps(_mm512_fmadd_ps(dx2, dx2, _mm512_mul_ps(dy2, dy2)), vmin_s);
            const __m512 s3 = _mm512_max_ps(_mm512_fmadd_ps(dx3, dx3, _mm512_mul_ps(dy3, dy3)), vmin_s);

            const __m512 d_approx = _mm512_add_ps(
                _mm512_fmadd_ps(s0, _mm512_rsqrt14_ps(s0), _mm512_mul_ps(s1, _mm512_rsqrt14_ps(s1))),
                _mm512_fmadd_ps(s2, _mm512_rsqrt14_ps(s2), _mm512_mul_ps(s3, _mm512_rsqrt14_ps(s3))));
            _mm512_storeu_ps(d_buf + ti * 16, d_approx);
            vmin = _mm512_min_ps(vmin, d_approx);
        }
        return _mm512_reduce_min_ps(_mm512_min_ps(vmin, vmin1));
    }

    const float* st_base = tree.scan_tiles_f32.data();
    for (int64_t ti = 0; ti < n_tiles; ++ti) {
        const float* st = st_base + ti * 128;
        const __m512 dx0 = _mm512_sub_ps(vqx0, _mm512_loadu_ps(st + 0));
        const __m512 dy0 = _mm512_sub_ps(vqy0, _mm512_loadu_ps(st + 16));
        const __m512 dx1 = _mm512_sub_ps(vqx1, _mm512_loadu_ps(st + 32));
        const __m512 dy1 = _mm512_sub_ps(vqy1, _mm512_loadu_ps(st + 48));
        const __m512 dx2 = _mm512_sub_ps(vqx2, _mm512_loadu_ps(st + 64));
        const __m512 dy2 = _mm512_sub_ps(vqy2, _mm512_loadu_ps(st + 80));
        const __m512 dx3 = _mm512_sub_ps(vqx3, _mm512_loadu_ps(st + 96));
        const __m512 dy3 = _mm512_sub_ps(vqy3, _mm512_loadu_ps(st + 112));

        const __m512 s0 = _mm512_max_ps(_mm512_fmadd_ps(dx0, dx0, _mm512_mul_ps(dy0, dy0)), vmin_s);
        const __m512 s1 = _mm512_max_ps(_mm512_fmadd_ps(dx1, dx1, _mm512_mul_ps(dy1, dy1)), vmin_s);
        const __m512 s2 = _mm512_max_ps(_mm512_fmadd_ps(dx2, dx2, _mm512_mul_ps(dy2, dy2)), vmin_s);
        const __m512 s3 = _mm512_max_ps(_mm512_fmadd_ps(dx3, dx3, _mm512_mul_ps(dy3, dy3)), vmin_s);

        const __m512 d_approx = _mm512_add_ps(
            _mm512_fmadd_ps(s0, _mm512_rsqrt14_ps(s0), _mm512_mul_ps(s1, _mm512_rsqrt14_ps(s1))),
            _mm512_fmadd_ps(s2, _mm512_rsqrt14_ps(s2), _mm512_mul_ps(s3, _mm512_rsqrt14_ps(s3))));
        _mm512_storeu_ps(d_buf + ti * 16, d_approx);
        vmin = _mm512_min_ps(vmin, d_approx);
    }
    return _mm512_reduce_min_ps(vmin);
}

// Inline exact IEEE-754 float64 4-corner L2 distance from 1 single 64-byte cache line (cb_raw + k*8).
// Single vsqrtpd instruction: 0 function calls, 0 sqrt@PLT, 0 ZMM spills, 100% bit-exact sum order.
#define BBX_MOTION_EXACT_DIST_AVX2(cb_raw_ptr, ok_idx, vq01, vq23, out_d) \
    do { \
        const double* _ck = (cb_raw_ptr) + (ok_idx) * 8; \
        const __m256d _d01 = _mm256_sub_pd((vq01), _mm256_loadu_pd(_ck)); \
        const __m256d _d23 = _mm256_sub_pd((vq23), _mm256_loadu_pd(_ck + 4)); \
        const __m256d _sq01 = _mm256_mul_pd(_d01, _d01); \
        const __m256d _sq23 = _mm256_mul_pd(_d23, _d23); \
        const __m256d _s = _mm256_hadd_pd(_sq01, _sq23); /* [s0, s2, s1, s3] */ \
        const __m256d _r = _mm256_sqrt_pd(_s);           /* [d0, d2, d1, d3] */ \
        const __m128d _lo = _mm256_castpd256_pd128(_r);  /* [d0, d2] */ \
        const __m128d _hi = _mm256_extractf128_pd(_r, 1);/* [d1, d3] */ \
        const __m128d _s01 = _mm_add_sd(_lo, _hi); \
        const __m128d _s012 = _mm_add_sd(_s01, _mm_unpackhi_pd(_lo, _lo)); \
        const __m128d _s0123 = _mm_add_sd(_s012, _mm_unpackhi_pd(_hi, _hi)); \
        (out_d) = _mm_cvtsd_f64(_s0123); \
    } while (0)

BBX_TARGET_AVX512_AVX2 static int64_t motion_scan_singlepass_avx512_fma(
        double qx0, double qy0, double qx1, double qy1,
        double qx2, double qy2, double qx3, double qy3,
        const MotionKdTree& tree,
        double best_d, int64_t best_k,
        double coord_scale) {
    const int64_t K = tree.K;
    const double* cb_raw = tree.cb_raw.data();
    alignas(64) float stack_buf[4096];
    std::vector<float> heap_buf;
    float* d_buf = stack_buf;
    if (tree.K_pad > 4096) {
        heap_buf.resize(static_cast<size_t>(tree.K_pad));
        d_buf = heap_buf.data();
    }
    const double min_approx = static_cast<double>(motion_scan_pass1_rect_avx512_fma(
        static_cast<float>(qx0), static_cast<float>(qy0),
        static_cast<float>(qx1), static_cast<float>(qy1),
        static_cast<float>(qx2), static_cast<float>(qy2),
        static_cast<float>(qx3), static_cast<float>(qy3),
        tree, d_buf));
    const double eps = 2.5e-4 * min_approx + 3.0e-5 * coord_scale + 6.0 * tree.max_rect_err + 3e-4;
    const __m512 vthresh = _mm512_set1_ps(static_cast<float>(min_approx + eps));
    const __m256d vq01 = _mm256_setr_pd(qx0, qy0, qx1, qy1);
    const __m256d vq23 = _mm256_setr_pd(qx2, qy2, qx3, qy3);
    for (int64_t k = 0; k < K; k += 16) {
        __mmask16 m = _mm512_cmp_ps_mask(_mm512_loadu_ps(d_buf + k), vthresh, _CMP_NGT_UQ);
        while (m != 0) {
            const int j = __builtin_ctz(static_cast<unsigned int>(m));
            m = static_cast<__mmask16>(m & (m - 1));
            const int64_t idx = k + j;
            if (idx >= K) break;
            double d;
            BBX_MOTION_EXACT_DIST_AVX2(cb_raw, idx, vq01, vq23, d);
            if (d < best_d || (d == best_d && idx < best_k)) {
                best_d = d;
                best_k = idx;
            }
        }
    }
    return best_k;
}

// Zero-call, zero-ZMM-spill 8D Corner-AABB KD-Tree with inlined AVX2 box LB +
// 16-wide AVX-512 rsqrt14 leaf filter + inlined vsqrtpd exact float64 verification!
// Returns -1 if leaves_visited > 24 so caller runs full scan (0 calls inside loop!).
BBX_TARGET_AVX512_AVX2 static int64_t motion_kd8_avx512(
        double qx0, double qy0, double qx1, double qy1,
        double qx2, double qy2, double qx3, double qy3,
        const MotionKdTree& tree, int64_t seed_k, double coord_scale,
        double& out_best_d, int64_t& out_best_k) {
    const MotionKdNode8F* nodes8f = tree.nodes8f.data();
    const MotionKdMeta8* meta8 = tree.meta8.data();
    const float* leaf_tiles = tree.leaf8_tiles_f32.data();
    const int64_t* leaf_orig = tree.leaf8_orig.data();
    const double* cb_raw = tree.cb_raw.data();

    const float fx0 = static_cast<float>(qx0), fy0 = static_cast<float>(qy0);
    const float fx1 = static_cast<float>(qx1), fy1 = static_cast<float>(qy1);
    const float fx2 = static_cast<float>(qx2), fy2 = static_cast<float>(qy2);
    const float fx3 = static_cast<float>(qx3), fy3 = static_cast<float>(qy3);

    const __m256d vq01 = _mm256_setr_pd(qx0, qy0, qx1, qy1);
    const __m256d vq23 = _mm256_setr_pd(qx2, qy2, qx3, qy3);
    const __m256 vq = _mm256_setr_ps(fx0, fy0, fx1, fy1, fx2, fy2, fx3, fy3);
    const __m256 vzero = _mm256_setzero_ps();
    const __m512 vqx0 = _mm512_set1_ps(fx0), vqy0 = _mm512_set1_ps(fy0);
    const __m512 vqx1 = _mm512_set1_ps(fx1), vqy1 = _mm512_set1_ps(fy1);
    const __m512 vqx2 = _mm512_set1_ps(fx2), vqy2 = _mm512_set1_ps(fy2);
    const __m512 vqx3 = _mm512_set1_ps(fx3), vqy3 = _mm512_set1_ps(fy3);
    const __m512 vmin_s = _mm512_set1_ps(1e-30f);

    double best_d = std::numeric_limits<double>::infinity();
    int64_t best_k = 0;
    if (seed_k >= 0 && seed_k < tree.K) {
        double sd;
        BBX_MOTION_EXACT_DIST_AVX2(cb_raw, seed_k, vq01, vq23, sd);
        if (std::isfinite(sd)) {
            best_d = sd;
            best_k = seed_k;
        }
    }

    const double eps_leaf = 2.0e-5 * coord_scale + 2e-4;
    const float box_margin = static_cast<float>(2.0e-5 * coord_scale + 1e-4);
    float box_thresh = std::isfinite(best_d)
        ? (static_cast<float>(best_d) + box_margin)
        : std::numeric_limits<float>::infinity();
    __m512 vthresh = _mm512_set1_ps(
        std::isfinite(best_d) ? static_cast<float>(best_d * (1.0 + 1.2e-4) + eps_leaf)
                              : std::numeric_limits<float>::infinity());

    struct StackItemF { int32_t nid; float lb; };
    StackItemF stack[64];
    int sp = 0;
    int leaves_visited = 0;
    stack[sp++] = {0, 0.0f};

    while (sp > 0) {
        const StackItemF cur = stack[--sp];
        if (cur.lb > box_thresh) continue;
        const MotionKdMeta8& m8 = meta8[cur.nid];
        if (m8.left < 0) {
            ++leaves_visited;
            if (leaves_visited > 24) {
                out_best_d = best_d;
                out_best_k = best_k;
                return -1;
            }
            const int32_t lid = m8.right;
            const int32_t cnt = m8.count;
            const float* lt = leaf_tiles + static_cast<size_t>(lid) * 128;
            const int64_t* lo = leaf_orig + static_cast<size_t>(lid) * 16;

            const __m512 dx0 = _mm512_sub_ps(vqx0, _mm512_loadu_ps(lt + 0));
            const __m512 dy0 = _mm512_sub_ps(vqy0, _mm512_loadu_ps(lt + 16));
            const __m512 dx1 = _mm512_sub_ps(vqx1, _mm512_loadu_ps(lt + 32));
            const __m512 dy1 = _mm512_sub_ps(vqy1, _mm512_loadu_ps(lt + 48));
            const __m512 dx2 = _mm512_sub_ps(vqx2, _mm512_loadu_ps(lt + 64));
            const __m512 dy2 = _mm512_sub_ps(vqy2, _mm512_loadu_ps(lt + 80));
            const __m512 dx3 = _mm512_sub_ps(vqx3, _mm512_loadu_ps(lt + 96));
            const __m512 dy3 = _mm512_sub_ps(vqy3, _mm512_loadu_ps(lt + 112));

            const __m512 s0 = _mm512_max_ps(_mm512_add_ps(_mm512_mul_ps(dx0, dx0), _mm512_mul_ps(dy0, dy0)), vmin_s);
            const __m512 s1 = _mm512_max_ps(_mm512_add_ps(_mm512_mul_ps(dx1, dx1), _mm512_mul_ps(dy1, dy1)), vmin_s);
            const __m512 s2 = _mm512_max_ps(_mm512_add_ps(_mm512_mul_ps(dx2, dx2), _mm512_mul_ps(dy2, dy2)), vmin_s);
            const __m512 s3 = _mm512_max_ps(_mm512_add_ps(_mm512_mul_ps(dx3, dx3), _mm512_mul_ps(dy3, dy3)), vmin_s);

            const __m512 d_approx = _mm512_add_ps(
                _mm512_add_ps(_mm512_mul_ps(s0, _mm512_rsqrt14_ps(s0)), _mm512_mul_ps(s1, _mm512_rsqrt14_ps(s1))),
                _mm512_add_ps(_mm512_mul_ps(s2, _mm512_rsqrt14_ps(s2)), _mm512_mul_ps(s3, _mm512_rsqrt14_ps(s3))));

            const uint32_t valid_mask = (cnt >= 16) ? 0xFFFFu : ((1u << cnt) - 1u);
            __m512 vcmp = vthresh;
            if (__builtin_expect(!std::isfinite(best_d), 0)) {
                const float lmin = _mm512_mask_reduce_min_ps(static_cast<__mmask16>(valid_mask), d_approx);
                vcmp = _mm512_set1_ps(static_cast<float>(static_cast<double>(lmin) * (1.0 + 3.0e-4) + 2.5 * eps_leaf));
            }
            uint32_t m = static_cast<uint32_t>(_mm512_cmp_ps_mask(d_approx, vcmp, _CMP_LE_OQ)) & valid_mask;
            while (m != 0) {
                const int j = __builtin_ctz(m);
                m &= m - 1u;
                const int64_t ok = lo[j];
                double d;
                BBX_MOTION_EXACT_DIST_AVX2(cb_raw, ok, vq01, vq23, d);
                if (d < best_d || (d == best_d && ok < best_k)) {
                    best_d = d;
                    best_k = ok;
                    box_thresh = static_cast<float>(best_d) + box_margin;
                    vthresh = _mm512_set1_ps(static_cast<float>(best_d * (1.0 + 1.2e-4) + eps_leaf));
                }
            }
        } else {
            const MotionKdNode8F& nd_l = nodes8f[m8.left];
            const __m256 vl = _mm256_max_ps(
                vzero,
                _mm256_max_ps(_mm256_sub_ps(_mm256_load_ps(nd_l.bmin), vq),
                              _mm256_sub_ps(vq, _mm256_load_ps(nd_l.bmax))));
            const __m256 vl2 = _mm256_mul_ps(vl, vl);
            const __m128 sl = _mm_hadd_ps(_mm256_castps256_ps128(vl2), _mm256_extractf128_ps(vl2, 1));
            const __m128 dlv = _mm_sqrt_ps(sl);
            const __m128 shl = _mm_movehdup_ps(dlv);
            const __m128 suml = _mm_add_ps(dlv, shl);
            const float dl = _mm_cvtss_f32(_mm_add_ss(suml, _mm_movehl_ps(shl, suml)));

            const MotionKdNode8F& nd_r = nodes8f[m8.right];
            const __m256 vr = _mm256_max_ps(
                vzero,
                _mm256_max_ps(_mm256_sub_ps(_mm256_load_ps(nd_r.bmin), vq),
                              _mm256_sub_ps(vq, _mm256_load_ps(nd_r.bmax))));
            const __m256 vr2 = _mm256_mul_ps(vr, vr);
            const __m128 sr = _mm_hadd_ps(_mm256_castps256_ps128(vr2), _mm256_extractf128_ps(vr2, 1));
            const __m128 drv = _mm_sqrt_ps(sr);
            const __m128 shr = _mm_movehdup_ps(drv);
            const __m128 sumr = _mm_add_ps(drv, shr);
            const float dr = _mm_cvtss_f32(_mm_add_ss(sumr, _mm_movehl_ps(shr, sumr)));

            if (dl <= dr) {
                if (dr <= box_thresh) stack[sp++] = {m8.right, dr};
                if (dl <= box_thresh) stack[sp++] = {m8.left, dl};
            } else {
                if (dl <= box_thresh) stack[sp++] = {m8.left, dl};
                if (dr <= box_thresh) stack[sp++] = {m8.right, dr};
            }
        }
    }
    return best_k;
}

BBX_TARGET_AVX512 static int64_t motion_scan_avx512(
        double qx0, double qy0, double qx1, double qy1,
        double qx2, double qy2, double qx3, double qy3,
        const MotionKdTree& tree,
        double best_d, int64_t best_k) {
    const int64_t K = tree.K;
    const bool q_finite = std::isfinite(qx0) && std::isfinite(qy0) &&
                          std::isfinite(qx1) && std::isfinite(qy1) &&
                          std::isfinite(qx2) && std::isfinite(qy2) &&
                          std::isfinite(qx3) && std::isfinite(qy3);
    const double qmax = q_finite ? std::max(
        std::max(std::max(std::fabs(qx0), std::fabs(qy0)), std::max(std::fabs(qx1), std::fabs(qy1))),
        std::max(std::max(std::fabs(qx2), std::fabs(qy2)), std::max(std::fabs(qx3), std::fabs(qy3))))
        : std::numeric_limits<double>::infinity();
    if (q_finite && qmax < 1e4 && tree.max_abs_coord < 1e4 && K > 0) {
        const double coord_scale = (qmax > tree.max_abs_coord) ? qmax : tree.max_abs_coord;
        if (bbx_cpu_has_avx512f_avx2_fma()) {
            return motion_scan_singlepass_avx512_fma(
                qx0, qy0, qx1, qy1, qx2, qy2, qx3, qy3, tree, best_d, best_k, coord_scale);
        }
        alignas(64) float stack_buf[4096];
        std::vector<float> heap_buf;
        float* d_buf = stack_buf;
        if (tree.K_pad > 4096) {
            heap_buf.resize(static_cast<size_t>(tree.K_pad));
            d_buf = heap_buf.data();
        }
        const float* x0f = tree.soa_x0_f.data(); const float* y0f = tree.soa_y0_f.data();
        const float* x1f = tree.soa_x1_f.data(); const float* y1f = tree.soa_y1_f.data();
        const float* x2f = tree.soa_x2_f.data(); const float* y2f = tree.soa_y2_f.data();
        const float* x3f = tree.soa_x3_f.data(); const float* y3f = tree.soa_y3_f.data();
        const __m512 vqx0 = _mm512_set1_ps(static_cast<float>(qx0));
        const __m512 vqy0 = _mm512_set1_ps(static_cast<float>(qy0));
        const __m512 vqx1 = _mm512_set1_ps(static_cast<float>(qx1));
        const __m512 vqy1 = _mm512_set1_ps(static_cast<float>(qy1));
        const __m512 vqx2 = _mm512_set1_ps(static_cast<float>(qx2));
        const __m512 vqy2 = _mm512_set1_ps(static_cast<float>(qy2));
        const __m512 vqx3 = _mm512_set1_ps(static_cast<float>(qx3));
        const __m512 vqy3 = _mm512_set1_ps(static_cast<float>(qy3));
        const __m512 vmin_s = _mm512_set1_ps(1e-30f);
        const __m512 v1p5 = _mm512_set1_ps(1.5f);
        const __m512 v0p5 = _mm512_set1_ps(0.5f);
        __m512 vmin = _mm512_set1_ps(std::numeric_limits<float>::infinity());
        for (int64_t k = 0; k < K; k += 16) {
            const __m512 dx0 = _mm512_sub_ps(vqx0, _mm512_loadu_ps(x0f + k));
            const __m512 dy0 = _mm512_sub_ps(vqy0, _mm512_loadu_ps(y0f + k));
            const __m512 dx1 = _mm512_sub_ps(vqx1, _mm512_loadu_ps(x1f + k));
            const __m512 dy1 = _mm512_sub_ps(vqy1, _mm512_loadu_ps(y1f + k));
            const __m512 dx2 = _mm512_sub_ps(vqx2, _mm512_loadu_ps(x2f + k));
            const __m512 dy2 = _mm512_sub_ps(vqy2, _mm512_loadu_ps(y2f + k));
            const __m512 dx3 = _mm512_sub_ps(vqx3, _mm512_loadu_ps(x3f + k));
            const __m512 dy3 = _mm512_sub_ps(vqy3, _mm512_loadu_ps(y3f + k));

            const __m512 s0 = _mm512_max_ps(_mm512_add_ps(_mm512_mul_ps(dx0, dx0), _mm512_mul_ps(dy0, dy0)), vmin_s);
            const __m512 s1 = _mm512_max_ps(_mm512_add_ps(_mm512_mul_ps(dx1, dx1), _mm512_mul_ps(dy1, dy1)), vmin_s);
            const __m512 s2 = _mm512_max_ps(_mm512_add_ps(_mm512_mul_ps(dx2, dx2), _mm512_mul_ps(dy2, dy2)), vmin_s);
            const __m512 s3 = _mm512_max_ps(_mm512_add_ps(_mm512_mul_ps(dx3, dx3), _mm512_mul_ps(dy3, dy3)), vmin_s);

            const __m512 r0 = _mm512_rsqrt14_ps(s0);
            const __m512 r1 = _mm512_rsqrt14_ps(s1);
            const __m512 r2 = _mm512_rsqrt14_ps(s2);
            const __m512 r3 = _mm512_rsqrt14_ps(s3);
            const __m512 y0 = _mm512_mul_ps(r0, _mm512_sub_ps(v1p5, _mm512_mul_ps(_mm512_mul_ps(v0p5, s0), _mm512_mul_ps(r0, r0))));
            const __m512 y1 = _mm512_mul_ps(r1, _mm512_sub_ps(v1p5, _mm512_mul_ps(_mm512_mul_ps(v0p5, s1), _mm512_mul_ps(r1, r1))));
            const __m512 y2 = _mm512_mul_ps(r2, _mm512_sub_ps(v1p5, _mm512_mul_ps(_mm512_mul_ps(v0p5, s2), _mm512_mul_ps(r2, r2))));
            const __m512 y3 = _mm512_mul_ps(r3, _mm512_sub_ps(v1p5, _mm512_mul_ps(_mm512_mul_ps(v0p5, s3), _mm512_mul_ps(r3, r3))));

            const __m512 d_f32 = _mm512_add_ps(
                _mm512_add_ps(_mm512_mul_ps(s0, y0), _mm512_mul_ps(s1, y1)),
                _mm512_add_ps(_mm512_mul_ps(s2, y2), _mm512_mul_ps(s3, y3)));
            _mm512_storeu_ps(d_buf + k, d_f32);
            vmin = _mm512_min_ps(vmin, d_f32);
        }
        const double min_f32 = static_cast<double>(_mm512_reduce_min_ps(vmin));
        const double eps = 3.2e-5 * coord_scale + 1.6e-5 * min_f32 + 2e-5;
        const __m512 vthresh = _mm512_set1_ps(static_cast<float>(min_f32 + eps));
        const double* cb_raw = tree.cb_raw.data();
        const __m256d vq01 = _mm256_setr_pd(qx0, qy0, qx1, qy1);
        const __m256d vq23 = _mm256_setr_pd(qx2, qy2, qx3, qy3);
        for (int64_t k = 0; k < K; k += 16) {
            __mmask16 m = _mm512_cmp_ps_mask(_mm512_loadu_ps(d_buf + k), vthresh, _CMP_NGT_UQ);
            while (m != 0) {
                const int j = __builtin_ctz(static_cast<unsigned int>(m));
                m = static_cast<__mmask16>(m & (m - 1));
                const int64_t idx = k + j;
                if (idx >= K) break;
                double d;
                BBX_MOTION_EXACT_DIST_AVX2(cb_raw, idx, vq01, vq23, d);
                if (d < best_d || (d == best_d && idx < best_k)) {
                    best_d = d;
                    best_k = idx;
                }
            }
        }
        return best_k;
    }

    const double* x0 = tree.soa_x0.data(); const double* y0 = tree.soa_y0.data();
    const double* x1 = tree.soa_x1.data(); const double* y1 = tree.soa_y1.data();
    const double* x2 = tree.soa_x2.data(); const double* y2 = tree.soa_y2.data();
    const double* x3 = tree.soa_x3.data(); const double* y3 = tree.soa_y3.data();

    const __m512d vqx0 = _mm512_set1_pd(qx0), vqy0 = _mm512_set1_pd(qy0);
    const __m512d vqx1 = _mm512_set1_pd(qx1), vqy1 = _mm512_set1_pd(qy1);
    const __m512d vqx2 = _mm512_set1_pd(qx2), vqy2 = _mm512_set1_pd(qy2);
    const __m512d vqx3 = _mm512_set1_pd(qx3), vqy3 = _mm512_set1_pd(qy3);
    __m512d vbest = _mm512_set1_pd(best_d);

    for (int64_t k = 0; k < K; k += 8) {
        const __m512d dx0 = _mm512_sub_pd(vqx0, _mm512_loadu_pd(x0 + k));
        const __m512d dy0 = _mm512_sub_pd(vqy0, _mm512_loadu_pd(y0 + k));
        const __m512d dx1 = _mm512_sub_pd(vqx1, _mm512_loadu_pd(x1 + k));
        const __m512d dy1 = _mm512_sub_pd(vqy1, _mm512_loadu_pd(y1 + k));
        const __m512d dx2 = _mm512_sub_pd(vqx2, _mm512_loadu_pd(x2 + k));
        const __m512d dy2 = _mm512_sub_pd(vqy2, _mm512_loadu_pd(y2 + k));
        const __m512d dx3 = _mm512_sub_pd(vqx3, _mm512_loadu_pd(x3 + k));
        const __m512d dy3 = _mm512_sub_pd(vqy3, _mm512_loadu_pd(y3 + k));

        const __m512d d0 = _mm512_sqrt_pd(_mm512_add_pd(_mm512_mul_pd(dx0, dx0), _mm512_mul_pd(dy0, dy0)));
        const __m512d d1 = _mm512_sqrt_pd(_mm512_add_pd(_mm512_mul_pd(dx1, dx1), _mm512_mul_pd(dy1, dy1)));
        const __m512d d2 = _mm512_sqrt_pd(_mm512_add_pd(_mm512_mul_pd(dx2, dx2), _mm512_mul_pd(dy2, dy2)));
        const __m512d d3 = _mm512_sqrt_pd(_mm512_add_pd(_mm512_mul_pd(dx3, dx3), _mm512_mul_pd(dy3, dy3)));

        const __m512d d = _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(d0, d1), d2), d3);
        const __mmask8 m = _mm512_cmp_pd_mask(d, vbest, _CMP_LE_OQ);
        if (m != 0) {
            alignas(64) double vals[8];
            _mm512_store_pd(vals, d);
            const int lim = (k + 8 <= K) ? 8 : static_cast<int>(K - k);
            for (int j = 0; j < lim; ++j) {
                const int64_t idx = k + j;
                if (vals[j] < best_d || (vals[j] == best_d && idx < best_k)) {
                    best_d = vals[j];
                    best_k = idx;
                }
            }
            vbest = _mm512_set1_pd(best_d);
        }
    }
    return best_k;
}

BBX_TARGET_AVX2 static int64_t motion_scan_avx2(
        double qx0, double qy0, double qx1, double qy1,
        double qx2, double qy2, double qx3, double qy3,
        const MotionKdTree& tree,
        double best_d, int64_t best_k) {
    const int64_t K = tree.K;
    const bool q_finite = std::isfinite(qx0) && std::isfinite(qy0) &&
                          std::isfinite(qx1) && std::isfinite(qy1) &&
                          std::isfinite(qx2) && std::isfinite(qy2) &&
                          std::isfinite(qx3) && std::isfinite(qy3);
    const double qmax = q_finite ? std::max(
        std::max(std::max(std::fabs(qx0), std::fabs(qy0)), std::max(std::fabs(qx1), std::fabs(qy1))),
        std::max(std::max(std::fabs(qx2), std::fabs(qy2)), std::max(std::fabs(qx3), std::fabs(qy3))))
        : std::numeric_limits<double>::infinity();
    if (q_finite && qmax < 1e4 && tree.max_abs_coord < 1e4 && K > 0) {
        const double coord_scale = (qmax > tree.max_abs_coord) ? qmax : tree.max_abs_coord;
        const float* x0f = tree.soa_x0_f.data(); const float* y0f = tree.soa_y0_f.data();
        const float* x1f = tree.soa_x1_f.data(); const float* y1f = tree.soa_y1_f.data();
        const float* x2f = tree.soa_x2_f.data(); const float* y2f = tree.soa_y2_f.data();
        const float* x3f = tree.soa_x3_f.data(); const float* y3f = tree.soa_y3_f.data();
        const __m256 vqx0 = _mm256_set1_ps(static_cast<float>(qx0));
        const __m256 vqy0 = _mm256_set1_ps(static_cast<float>(qy0));
        const __m256 vqx1 = _mm256_set1_ps(static_cast<float>(qx1));
        const __m256 vqy1 = _mm256_set1_ps(static_cast<float>(qy1));
        const __m256 vqx2 = _mm256_set1_ps(static_cast<float>(qx2));
        const __m256 vqy2 = _mm256_set1_ps(static_cast<float>(qy2));
        const __m256 vqx3 = _mm256_set1_ps(static_cast<float>(qx3));
        const __m256 vqy3 = _mm256_set1_ps(static_cast<float>(qy3));
        const __m256 vmin_s = _mm256_set1_ps(1e-30f);
        const __m256 v1p5 = _mm256_set1_ps(1.5f);
        const __m256 v0p5 = _mm256_set1_ps(0.5f);

        alignas(32) float stack_buf[4096];
        std::vector<float> heap_buf;
        float* d_buf = stack_buf;
        if (tree.K_pad > 4096) {
            heap_buf.resize(static_cast<size_t>(tree.K_pad));
            d_buf = heap_buf.data();
        }
        __m256 vmin = _mm256_set1_ps(std::numeric_limits<float>::infinity());
        for (int64_t k = 0; k < K; k += 8) {
            const __m256 dx0 = _mm256_sub_ps(vqx0, _mm256_loadu_ps(x0f + k));
            const __m256 dy0 = _mm256_sub_ps(vqy0, _mm256_loadu_ps(y0f + k));
            const __m256 dx1 = _mm256_sub_ps(vqx1, _mm256_loadu_ps(x1f + k));
            const __m256 dy1 = _mm256_sub_ps(vqy1, _mm256_loadu_ps(y1f + k));
            const __m256 dx2 = _mm256_sub_ps(vqx2, _mm256_loadu_ps(x2f + k));
            const __m256 dy2 = _mm256_sub_ps(vqy2, _mm256_loadu_ps(y2f + k));
            const __m256 dx3 = _mm256_sub_ps(vqx3, _mm256_loadu_ps(x3f + k));
            const __m256 dy3 = _mm256_sub_ps(vqy3, _mm256_loadu_ps(y3f + k));

            const __m256 s0 = _mm256_max_ps(_mm256_add_ps(_mm256_mul_ps(dx0, dx0), _mm256_mul_ps(dy0, dy0)), vmin_s);
            const __m256 s1 = _mm256_max_ps(_mm256_add_ps(_mm256_mul_ps(dx1, dx1), _mm256_mul_ps(dy1, dy1)), vmin_s);
            const __m256 s2 = _mm256_max_ps(_mm256_add_ps(_mm256_mul_ps(dx2, dx2), _mm256_mul_ps(dy2, dy2)), vmin_s);
            const __m256 s3 = _mm256_max_ps(_mm256_add_ps(_mm256_mul_ps(dx3, dx3), _mm256_mul_ps(dy3, dy3)), vmin_s);

            const __m256 r0 = _mm256_rsqrt_ps(s0);
            const __m256 r1 = _mm256_rsqrt_ps(s1);
            const __m256 r2 = _mm256_rsqrt_ps(s2);
            const __m256 r3 = _mm256_rsqrt_ps(s3);
            const __m256 y0 = _mm256_mul_ps(r0, _mm256_sub_ps(v1p5, _mm256_mul_ps(_mm256_mul_ps(v0p5, s0), _mm256_mul_ps(r0, r0))));
            const __m256 y1 = _mm256_mul_ps(r1, _mm256_sub_ps(v1p5, _mm256_mul_ps(_mm256_mul_ps(v0p5, s1), _mm256_mul_ps(r1, r1))));
            const __m256 y2 = _mm256_mul_ps(r2, _mm256_sub_ps(v1p5, _mm256_mul_ps(_mm256_mul_ps(v0p5, s2), _mm256_mul_ps(r2, r2))));
            const __m256 y3 = _mm256_mul_ps(r3, _mm256_sub_ps(v1p5, _mm256_mul_ps(_mm256_mul_ps(v0p5, s3), _mm256_mul_ps(r3, r3))));

            const __m256 d_f32 = _mm256_add_ps(
                _mm256_add_ps(_mm256_mul_ps(s0, y0), _mm256_mul_ps(s1, y1)),
                _mm256_add_ps(_mm256_mul_ps(s2, y2), _mm256_mul_ps(s3, y3)));
            _mm256_storeu_ps(d_buf + k, d_f32);
            vmin = _mm256_min_ps(vmin, d_f32);
        }
        const __m128 m128 = _mm_min_ps(_mm256_castps256_ps128(vmin), _mm256_extractf128_ps(vmin, 1));
        const __m128 m64 = _mm_min_ps(m128, _mm_movehl_ps(m128, m128));
        const __m128 m32 = _mm_min_ss(m64, _mm_shuffle_ps(m64, m64, 1));
        const double min_f32 = static_cast<double>(_mm_cvtss_f32(m32));
        const double eps = 3.2e-5 * coord_scale + 1.6e-5 * min_f32 + 2e-5;
        const __m256 vthresh = _mm256_set1_ps(static_cast<float>(min_f32 + eps));
        const double* cb_raw = tree.cb_raw.data();
        const __m256d vq01 = _mm256_setr_pd(qx0, qy0, qx1, qy1);
        const __m256d vq23 = _mm256_setr_pd(qx2, qy2, qx3, qy3);
        for (int64_t k = 0; k < K; k += 8) {
            int mask = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(d_buf + k), vthresh, _CMP_NGT_UQ));
            while (mask != 0) {
                const int j = __builtin_ctz(static_cast<unsigned int>(mask));
                mask &= mask - 1;
                const int64_t idx = k + j;
                if (idx >= K) break;
                double d;
                BBX_MOTION_EXACT_DIST_AVX2(cb_raw, idx, vq01, vq23, d);
                if (d < best_d || (d == best_d && idx < best_k)) {
                    best_d = d;
                    best_k = idx;
                }
            }
        }
        return best_k;
    }

    const double* x0 = tree.soa_x0.data(); const double* y0 = tree.soa_y0.data();
    const double* x1 = tree.soa_x1.data(); const double* y1 = tree.soa_y1.data();
    const double* x2 = tree.soa_x2.data(); const double* y2 = tree.soa_y2.data();
    const double* x3 = tree.soa_x3.data(); const double* y3 = tree.soa_y3.data();

    const __m256d vqx0 = _mm256_set1_pd(qx0), vqy0 = _mm256_set1_pd(qy0);
    const __m256d vqx1 = _mm256_set1_pd(qx1), vqy1 = _mm256_set1_pd(qy1);
    const __m256d vqx2 = _mm256_set1_pd(qx2), vqy2 = _mm256_set1_pd(qy2);
    const __m256d vqx3 = _mm256_set1_pd(qx3), vqy3 = _mm256_set1_pd(qy3);
    __m256d vbest = _mm256_set1_pd(best_d);

    for (int64_t k = 0; k < K; k += 4) {
        const __m256d dx0 = _mm256_sub_pd(vqx0, _mm256_loadu_pd(x0 + k));
        const __m256d dy0 = _mm256_sub_pd(vqy0, _mm256_loadu_pd(y0 + k));
        const __m256d dx1 = _mm256_sub_pd(vqx1, _mm256_loadu_pd(x1 + k));
        const __m256d dy1 = _mm256_sub_pd(vqy1, _mm256_loadu_pd(y1 + k));
        const __m256d dx2 = _mm256_sub_pd(vqx2, _mm256_loadu_pd(x2 + k));
        const __m256d dy2 = _mm256_sub_pd(vqy2, _mm256_loadu_pd(y2 + k));
        const __m256d dx3 = _mm256_sub_pd(vqx3, _mm256_loadu_pd(x3 + k));
        const __m256d dy3 = _mm256_sub_pd(vqy3, _mm256_loadu_pd(y3 + k));

        const __m256d d0 = _mm256_sqrt_pd(_mm256_add_pd(_mm256_mul_pd(dx0, dx0), _mm256_mul_pd(dy0, dy0)));
        const __m256d d1 = _mm256_sqrt_pd(_mm256_add_pd(_mm256_mul_pd(dx1, dx1), _mm256_mul_pd(dy1, dy1)));
        const __m256d d2 = _mm256_sqrt_pd(_mm256_add_pd(_mm256_mul_pd(dx2, dx2), _mm256_mul_pd(dy2, dy2)));
        const __m256d d3 = _mm256_sqrt_pd(_mm256_add_pd(_mm256_mul_pd(dx3, dx3), _mm256_mul_pd(dy3, dy3)));

        const __m256d d = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(d0, d1), d2), d3);
        const int mask = _mm256_movemask_pd(_mm256_cmp_pd(d, vbest, _CMP_LE_OQ));
        if (mask != 0) {
            alignas(32) double vals[4];
            _mm256_store_pd(vals, d);
            const int lim = (k + 4 <= K) ? 4 : static_cast<int>(K - k);
            for (int j = 0; j < lim; ++j) {
                const int64_t idx = k + j;
                if (vals[j] < best_d || (vals[j] == best_d && idx < best_k)) {
                    best_d = vals[j];
                    best_k = idx;
                }
            }
            vbest = _mm256_set1_pd(best_d);
        }
    }
    return best_k;
}
#endif

static int64_t motion_scan_dispatch(
        double qx0, double qy0, double qx1, double qy1,
        double qx2, double qy2, double qx3, double qy3,
        const MotionKdTree& tree,
        double init_best_d = std::numeric_limits<double>::infinity(),
        int64_t init_best_k = 0) {
#if BBX_HAVE_X86_SIMD
    static const int simd_level = []() -> int {
        if (__builtin_cpu_supports("avx512f")) return 2;
        if (__builtin_cpu_supports("avx2")) return 1;
        return 0;
    }();
    if (simd_level == 2) {
        return motion_scan_avx512(qx0, qy0, qx1, qy1, qx2, qy2, qx3, qy3, tree, init_best_d, init_best_k);
    }
    if (simd_level == 1) {
        return motion_scan_avx2(qx0, qy0, qx1, qy1, qx2, qy2, qx3, qy3, tree, init_best_d, init_best_k);
    }
#endif
    return motion_scan_scalar(qx0, qy0, qx1, qy1, qx2, qy2, qx3, qy3, tree, init_best_d, init_best_k);
}

BBX_NO_FMA static inline int64_t match_single_motion_query(
        double qx0, double qy0, double qx1, double qy1,
        double qx2, double qy2, double qx3, double qy3,
        const MotionKdTree& tree, int64_t seed_k = -1) {
    const double qLx = qx0 - qx3, qLy = qy0 - qy3;
    const double qWx = qx0 - qx1, qWy = qy0 - qy1;
    const double qL_sq = qLx * qLx + qLy * qLy;
    const double qW_sq = qWx * qWx + qWy * qWy;
    const bool mismatched_box = (tree.K <= 32 || tree.has_nonfinite || !tree.cb_sum_valid ||
        qL_sq < tree.min_L_sq * 0.85 || qL_sq > tree.max_L_sq * 1.15 ||
        qW_sq < tree.min_W_sq * 0.85 || qW_sq > tree.max_W_sq * 1.15);
    if (seed_k < 0 && !mismatched_box && tree.zero_motion_k >= 0) {
        seed_k = tree.zero_motion_k;
    }

#if BBX_HAVE_X86_SIMD
    if (__builtin_expect(bbx_cpu_has_avx512f_avx2_fma() && tree.K > 0, 1)) {
        const bool q_finite = std::isfinite(qx0) && std::isfinite(qy0) &&
                              std::isfinite(qx1) && std::isfinite(qy1) &&
                              std::isfinite(qx2) && std::isfinite(qy2) &&
                              std::isfinite(qx3) && std::isfinite(qy3);
        const double qmax = q_finite ? std::max(
            std::max(std::max(std::fabs(qx0), std::fabs(qy0)), std::max(std::fabs(qx1), std::fabs(qy1))),
            std::max(std::max(std::fabs(qx2), std::fabs(qy2)), std::max(std::fabs(qx3), std::fabs(qy3))))
            : std::numeric_limits<double>::infinity();
        if (__builtin_expect(q_finite && qmax < 1e4 && tree.max_abs_coord < 1e4, 1)) {
            const double coord_scale = (qmax > tree.max_abs_coord) ? qmax : tree.max_abs_coord;
            if (!mismatched_box) {
                double bd = std::numeric_limits<double>::infinity();
                int64_t bk = 0;
                const int64_t res = motion_kd8_avx512(
                    qx0, qy0, qx1, qy1, qx2, qy2, qx3, qy3, tree, seed_k, coord_scale, bd, bk);
                if (__builtin_expect(res >= 0, 1)) return res;
                return motion_scan_singlepass_avx512_fma(
                    qx0, qy0, qx1, qy1, qx2, qy2, qx3, qy3, tree, bd, bk, coord_scale);
            }
            return motion_scan_singlepass_avx512_fma(
                qx0, qy0, qx1, qy1, qx2, qy2, qx3, qy3, tree,
                std::numeric_limits<double>::infinity(), 0, coord_scale);
        }
    }
#endif

    if (mismatched_box) {
        double init_d = std::numeric_limits<double>::infinity();
        int64_t init_k = 0;
        if (seed_k >= 0 && seed_k < tree.K) {
            const double sd = motion_exact_dist_k(qx0, qy0, qx1, qy1, qx2, qy2, qx3, qy3, tree, seed_k);
            if (std::isfinite(sd)) { init_d = sd; init_k = seed_k; }
        }
        return motion_scan_dispatch(qx0, qy0, qx1, qy1, qx2, qy2, qx3, qy3, tree, init_d, init_k);
    }
    const MotionKdNode* nodes = tree.nodes.data();
    const double* cb_ord = tree.cb_ord.data();
    const double* csx = tree.csx.data();
    const double* csy = tree.csy.data();
    const int64_t* orig = tree.orig.data();

    const double qsx = qx0 + qx1 + qx2 + qx3;
    const double qsy = qy0 + qy1 + qy2 + qy3;

    double best_d = std::numeric_limits<double>::infinity();
    double thresh_sq = std::numeric_limits<double>::infinity();
    int64_t best_k = 0;
    if (seed_k >= 0 && seed_k < tree.K) {
        const double sd = motion_exact_dist_k(qx0, qy0, qx1, qy1, qx2, qy2, qx3, qy3, tree, seed_k);
        if (std::isfinite(sd)) {
            best_d = sd;
            best_k = seed_k;
            const double t = best_d + 1e-6;
            thresh_sq = t * t;
        }
    }

    struct StackItem { int32_t nid; double dist_sq; };
    StackItem stack[64];
    int sp = 0;
    int leaves_visited = 0;
    stack[sp++] = {0, 0.0};
    while (sp > 0) {
        const StackItem cur = stack[--sp];
        if (cur.dist_sq > thresh_sq) {
            continue;
        }
        const MotionKdNode& nd = nodes[cur.nid];
        if (nd.left < 0) {
            ++leaves_visited;
            if (leaves_visited > 10) {
                return motion_scan_dispatch(qx0, qy0, qx1, qy1, qx2, qy2, qx3, qy3, tree, best_d, best_k);
            }
            const int32_t start = nd.right;
            const int32_t end = start + nd.count;
            for (int32_t i = start; i < end; ++i) {
                const double ldx = qsx - csx[i];
                const double ldy = qsy - csy[i];
                if (ldx * ldx + ldy * ldy <= thresh_sq) {
                    const double* ck = cb_ord + i * 8;
                    const double dx0 = qx0 - ck[0], dy0 = qy0 - ck[1];
                    const double dx1 = qx1 - ck[2], dy1 = qy1 - ck[3];
                    const double dx2 = qx2 - ck[4], dy2 = qy2 - ck[5];
                    const double dx3 = qx3 - ck[6], dy3 = qy3 - ck[7];
                    const double s0 = dx0 * dx0 + dy0 * dy0;
                    const double s1 = dx1 * dx1 + dy1 * dy1;
                    const double s2 = dx2 * dx2 + dy2 * dy2;
                    const double s3 = dx3 * dx3 + dy3 * dy3;
                    if (s0 + s1 + s2 + s3 <= thresh_sq) {
                        const double d = ((std::sqrt(s0) + std::sqrt(s1)) + std::sqrt(s2)) + std::sqrt(s3);
                        const int64_t ok = orig[i];
                        if (d < best_d || (d == best_d && ok < best_k)) {
                            best_d = d;
                            best_k = ok;
                            const double t = best_d + 1e-6;
                            thresh_sq = t * t;
                        }
                    }
                }
            }
        } else {
            const double dl = motion_box_dist_sq(qsx, qsy, nodes[nd.left]);
            const double dr = motion_box_dist_sq(qsx, qsy, nodes[nd.right]);
            if (dl <= dr) {
                if (dr <= thresh_sq) stack[sp++] = {nd.right, dr};
                if (dl <= thresh_sq) stack[sp++] = {nd.left, dl};
            } else {
                if (dl <= thresh_sq) stack[sp++] = {nd.left, dl};
                if (dr <= thresh_sq) stack[sp++] = {nd.right, dr};
            }
        }
    }
    return best_k;
}

BBX_NO_FMA void match_tokens_step_kd_kernel(
        const double* __restrict__ q_ptr,
        int64_t N,
        const MotionKdTree& tree,
        int64_t* __restrict__ out_ptr) {
    for (int64_t n = 0; n < N; ++n) {
        const double* q = q_ptr + n * 8;
        out_ptr[n] = match_single_motion_query(
            q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7], tree);
    }
}

torch::Tensor match_tokens_step_cpu(
        torch::Tensor cur_local,
        torch::Tensor cb,
        torch::Tensor cb_sum) {
    TORCH_CHECK(cur_local.device().is_cpu() && cb.device().is_cpu() && cb_sum.device().is_cpu(),
                "match_tokens_step_cpu expects CPU tensors");
    auto ql = cur_local.contiguous();
    auto cbc = cb.contiguous();
    auto cbs = cb_sum.contiguous();
    TORCH_CHECK(ql.scalar_type() == torch::kFloat64 && cbc.scalar_type() == torch::kFloat64 &&
                cbs.scalar_type() == torch::kFloat64,
                "match_tokens_step_cpu expects float64 tensors");
    const bool ql_ok = (ql.dim() == 3 && ql.size(1) == 4 && ql.size(2) == 2) ||
                       (ql.dim() == 2 && ql.size(1) == 8);
    TORCH_CHECK(ql_ok, "cur_local must have shape (N, 4, 2) or (N, 8), got ", ql.sizes());
    const bool cb_ok = (cbc.dim() == 3 && cbc.size(1) == 4 && cbc.size(2) == 2) ||
                       (cbc.dim() == 2 && cbc.size(1) == 8);
    TORCH_CHECK(cb_ok, "cb must have shape (K, 4, 2) or (K, 8), got ", cbc.sizes());

    const int64_t N = ql.size(0);
    const int64_t K = cbc.size(0);
    TORCH_CHECK(cbs.dim() == 2 && cbs.size(0) == K && cbs.size(1) == 2,
                "cb_sum must have shape (K, 2) matching cb.size(0)=", K, ", got ", cbs.sizes());
    TORCH_CHECK(K > 0 || N == 0,
                "cb must be non-empty when cur_local is non-empty");
    auto out = torch::empty({N}, torch::TensorOptions().dtype(torch::kInt64));
    if (N == 0) {
        return out;
    }

    const double* q_ptr = ql.data_ptr<double>();
    const double* cb_ptr = cbc.data_ptr<double>();
    const double* cbs_ptr = cbs.data_ptr<double>();
    int64_t* out_ptr = out.data_ptr<int64_t>();

    auto tree = get_or_build_motion_kd(cb_ptr, cbs_ptr, K);
    match_tokens_step_kd_kernel(q_ptr, N, *tree, out_ptr);
    return out;
}

BBX_NO_FMA void match_tokens_step_update_cpu(
        torch::Tensor cc_x,
        torch::Tensor cc_y,
        torch::Tensor prev_pos,
        torch::Tensor prev_heading,
        torch::Tensor cos_f32,
        torch::Tensor sin_f32,
        torch::Tensor valid_prev,
        torch::Tensor cb,
        torch::Tensor cb_sum,
        torch::Tensor token_indices,
        torch::Tensor token_contours,
        int64_t step_idx,
        int64_t cb_handle) {
    TORCH_CHECK(cc_x.device().is_cpu() && cc_y.device().is_cpu() &&
                prev_pos.device().is_cpu() && prev_heading.device().is_cpu() &&
                cos_f32.device().is_cpu() && sin_f32.device().is_cpu() &&
                valid_prev.device().is_cpu() && cb.device().is_cpu() &&
                cb_sum.device().is_cpu() && token_indices.device().is_cpu() &&
                token_contours.device().is_cpu(),
                "match_tokens_step_update_cpu expects CPU tensors");
    TORCH_CHECK(cc_x.is_contiguous() && cc_y.is_contiguous() &&
                prev_pos.is_contiguous() && prev_heading.is_contiguous() &&
                cos_f32.is_contiguous() && sin_f32.is_contiguous() &&
                valid_prev.is_contiguous() && token_indices.is_contiguous() &&
                token_contours.is_contiguous(),
                "match_tokens_step_update_cpu expects contiguous state/output tensors");
    auto cbc = cb.contiguous();
    auto cbs = cb_sum.contiguous();

    TORCH_CHECK(cc_x.scalar_type() == torch::kFloat64 && cc_y.scalar_type() == torch::kFloat64,
                "cc_x and cc_y must be float64");
    TORCH_CHECK(prev_pos.scalar_type() == torch::kFloat32 && prev_heading.scalar_type() == torch::kFloat32 &&
                cos_f32.scalar_type() == torch::kFloat32 && sin_f32.scalar_type() == torch::kFloat32,
                "prev_pos, prev_heading, cos_f32, sin_f32 must be float32");
    TORCH_CHECK(valid_prev.scalar_type() == torch::kBool, "valid_prev must be bool");
    TORCH_CHECK(cbc.scalar_type() == torch::kFloat64 && cbs.scalar_type() == torch::kFloat64,
                "cb and cb_sum must be float64");
    TORCH_CHECK(token_indices.scalar_type() == torch::kInt64 &&
                token_contours.scalar_type() == torch::kFloat32,
                "token_indices must be int64 and token_contours must be float32");

    TORCH_CHECK(cc_x.dim() == 2 && cc_x.size(1) == 4 && cc_y.dim() == 2 &&
                cc_y.size(0) == cc_x.size(0) && cc_y.size(1) == 4,
                "cc_x and cc_y must have shape (N, 4)");
    const int64_t N = cc_x.size(0);
    TORCH_CHECK(prev_pos.dim() == 2 && prev_pos.size(0) == N && prev_pos.size(1) == 2,
                "prev_pos must have shape (N, 2)");
    TORCH_CHECK(prev_heading.dim() == 1 && prev_heading.size(0) == N,
                "prev_heading must have shape (N,)");
    TORCH_CHECK(cos_f32.dim() == 1 && cos_f32.size(0) == N &&
                sin_f32.dim() == 1 && sin_f32.size(0) == N,
                "cos_f32 and sin_f32 must have shape (N,)");
    TORCH_CHECK(valid_prev.dim() == 1 && valid_prev.size(0) == N,
                "valid_prev must have shape (N,)");
    const bool cb_ok = (cbc.dim() == 3 && cbc.size(1) == 4 && cbc.size(2) == 2) ||
                       (cbc.dim() == 2 && cbc.size(1) == 8);
    TORCH_CHECK(cb_ok, "cb must have shape (K, 4, 2) or (K, 8)");
    const int64_t K = cbc.size(0);
    TORCH_CHECK(cbs.dim() == 2 && cbs.size(0) == K && cbs.size(1) == 2,
                "cb_sum must have shape (K, 2)");
    TORCH_CHECK(K > 0 || N == 0, "cb must be non-empty when N > 0");
    TORCH_CHECK(token_indices.dim() == 2 && token_indices.size(0) == N,
                "token_indices must have shape (N, num_tokens)");
    const int64_t num_tokens = token_indices.size(1);
    TORCH_CHECK(step_idx >= 0 && step_idx < num_tokens,
                "step_idx out of range: ", step_idx, " vs ", num_tokens);
    TORCH_CHECK(token_contours.dim() == 4 && token_contours.size(0) == N &&
                token_contours.size(1) == num_tokens && token_contours.size(2) == 4 &&
                token_contours.size(3) == 2,
                "token_contours must have shape (N, num_tokens, 4, 2)");

    if (N == 0) {
        return;
    }

    const double* ccx_ptr = cc_x.data_ptr<double>();
    const double* ccy_ptr = cc_y.data_ptr<double>();
    float* ppos_ptr = prev_pos.data_ptr<float>();
    float* phead_ptr = prev_heading.data_ptr<float>();
    const float* cos_ptr = cos_f32.data_ptr<float>();
    const float* sin_ptr = sin_f32.data_ptr<float>();
    const bool* vp_ptr = valid_prev.data_ptr<bool>();
    const double* cb_ptr = cbc.data_ptr<double>();
    const double* cbs_ptr = cbs.data_ptr<double>();
    int64_t* tidx_ptr = token_indices.data_ptr<int64_t>();
    float* tcon_ptr = token_contours.data_ptr<float>();

    auto tree = get_motion_kd_by_handle(cb_handle, K);
    if (!tree) {
        tree = get_or_build_motion_kd(cb_ptr, cbs_ptr, K);
    }
    const double* snap_cb_ptr = tree->cb_raw.data();

    for (int64_t n = 0; n < N; ++n) {
        const double ct = static_cast<double>(cos_ptr[n]);
        const double st = static_cast<double>(sin_ptr[n]);
        const double px = static_cast<double>(ppos_ptr[n * 2 + 0]);
        const double py = static_cast<double>(ppos_ptr[n * 2 + 1]);
        const double* cx = ccx_ptr + n * 4;
        const double* cy = ccy_ptr + n * 4;

        const double dx0 = cx[0] - px, dy0 = cy[0] - py;
        const double dx1 = cx[1] - px, dy1 = cy[1] - py;
        const double dx2 = cx[2] - px, dy2 = cy[2] - py;
        const double dx3 = cx[3] - px, dy3 = cy[3] - py;

        const double qx0 = dx0 * ct + dy0 * st, qy0 = -dx0 * st + dy0 * ct;
        const double qx1 = dx1 * ct + dy1 * st, qy1 = -dx1 * st + dy1 * ct;
        const double qx2 = dx2 * ct + dy2 * st, qy2 = -dx2 * st + dy2 * ct;
        const double qx3 = dx3 * ct + dy3 * st, qy3 = -dx3 * st + dy3 * ct;

        const int64_t seed_k = (step_idx > 0) ? tidx_ptr[n * num_tokens + step_idx - 1] : -1;
        const int64_t k = match_single_motion_query(qx0, qy0, qx1, qy1, qx2, qy2, qx3, qy3, *tree, seed_k);
        tidx_ptr[n * num_tokens + step_idx] = k;

        const double* ck = snap_cb_ptr + k * 8;
        double mw_x[4], mw_y[4];
        float* dst = tcon_ptr + (n * num_tokens + step_idx) * 8;
        for (int c = 0; c < 4; ++c) {
            const double wx = ck[c * 2 + 0];
            const double wy = ck[c * 2 + 1];
            mw_x[c] = wx * ct - wy * st + px;
            mw_y[c] = wx * st + wy * ct + py;
            dst[c * 2 + 0] = static_cast<float>(mw_x[c]);
            dst[c * 2 + 1] = static_cast<float>(mw_y[c]);
        }

        if (vp_ptr[n]) {
            ppos_ptr[n * 2 + 0] = static_cast<float>(((mw_x[0] + mw_x[1]) + (mw_x[2] + mw_x[3])) / 4.0);
            ppos_ptr[n * 2 + 1] = static_cast<float>(((mw_y[0] + mw_y[1]) + (mw_y[2] + mw_y[3])) / 4.0);
            phead_ptr[n] = static_cast<float>(std::atan2(mw_y[0] - mw_y[3], mw_x[0] - mw_x[3]));
        }
    }
}

BBX_NO_FMA void match_tokens_multi_type_step_update_cpu(
        torch::Tensor cur_x,
        torch::Tensor cur_y,
        torch::Tensor cos_cur,
        torch::Tensor sin_cur,
        torch::Tensor prev_pos,
        torch::Tensor prev_heading,
        torch::Tensor cos_f32,
        torch::Tensor sin_f32,
        torch::Tensor valid_prev,
        torch::Tensor agent_types,
        int64_t handle_veh,
        int64_t handle_ped,
        int64_t handle_cyc,
        torch::Tensor token_indices,
        torch::Tensor token_pos,
        torch::Tensor token_heading,
        int64_t step_idx) {
    TORCH_CHECK(cur_x.device().is_cpu() && cur_y.device().is_cpu() &&
                cos_cur.device().is_cpu() && sin_cur.device().is_cpu() &&
                prev_pos.device().is_cpu() && prev_heading.device().is_cpu() &&
                cos_f32.device().is_cpu() && sin_f32.device().is_cpu() &&
                valid_prev.device().is_cpu() && agent_types.device().is_cpu() &&
                token_indices.device().is_cpu() && token_pos.device().is_cpu() &&
                token_heading.device().is_cpu(),
                "match_tokens_multi_type_step_update_cpu expects CPU tensors");
    TORCH_CHECK(prev_pos.is_contiguous() && prev_heading.is_contiguous() &&
                token_indices.is_contiguous() && token_pos.is_contiguous() &&
                token_heading.is_contiguous(),
                "match_tokens_multi_type_step_update_cpu expects contiguous in-place output tensors");
    TORCH_CHECK(cur_x.scalar_type() == torch::kFloat32 && cur_y.scalar_type() == torch::kFloat32 &&
                cos_cur.scalar_type() == torch::kFloat32 && sin_cur.scalar_type() == torch::kFloat32 &&
                prev_pos.scalar_type() == torch::kFloat32 && prev_heading.scalar_type() == torch::kFloat32 &&
                cos_f32.scalar_type() == torch::kFloat32 && sin_f32.scalar_type() == torch::kFloat32 &&
                token_pos.scalar_type() == torch::kFloat32 && token_heading.scalar_type() == torch::kFloat32,
                "match_tokens_multi_type_step_update_cpu expects float32 position/trig/output tensors");
    TORCH_CHECK(valid_prev.scalar_type() == torch::kBool,
                "valid_prev must be bool");
    TORCH_CHECK(agent_types.scalar_type() == torch::kInt64 && token_indices.scalar_type() == torch::kInt64,
                "agent_types and token_indices must be int64");

    TORCH_CHECK(token_indices.dim() == 2 && token_indices.size(1) > 0,
                "token_indices must have shape (N, num_tokens) with num_tokens > 0");
    const int64_t N = token_indices.size(0);
    const int64_t num_tokens = token_indices.size(1);
    TORCH_CHECK(step_idx >= 0 && step_idx < num_tokens, "step_idx out of range");

    const bool is_2d = (cur_x.dim() == 2);
    if (is_2d) {
        TORCH_CHECK(cur_x.size(0) == num_tokens && cur_x.size(1) == N,
                    "2D cur_x must have shape (num_tokens, N), got ", cur_x.sizes());
        TORCH_CHECK(cur_y.dim() == 2 && cur_y.size(0) == num_tokens && cur_y.size(1) == N,
                    "2D cur_y shape mismatch");
        TORCH_CHECK(cos_cur.dim() == 2 && cos_cur.size(0) == num_tokens && cos_cur.size(1) == N,
                    "2D cos_cur shape mismatch");
        TORCH_CHECK(sin_cur.dim() == 2 && sin_cur.size(0) == num_tokens && sin_cur.size(1) == N,
                    "2D sin_cur shape mismatch");
        TORCH_CHECK(valid_prev.dim() == 2 && valid_prev.size(0) == num_tokens && valid_prev.size(1) == N,
                    "2D valid_prev shape mismatch");
    } else {
        TORCH_CHECK(cur_x.dim() == 1 && cur_x.size(0) == N, "cur_x shape mismatch");
        TORCH_CHECK(cur_y.dim() == 1 && cur_y.size(0) == N, "cur_y shape mismatch");
        TORCH_CHECK(cos_cur.dim() == 1 && cos_cur.size(0) == N, "cos_cur shape mismatch");
        TORCH_CHECK(sin_cur.dim() == 1 && sin_cur.size(0) == N, "sin_cur shape mismatch");
        TORCH_CHECK(valid_prev.dim() == 1 && valid_prev.size(0) == N, "valid_prev shape mismatch");
    }
    TORCH_CHECK(prev_pos.dim() == 2 && prev_pos.size(0) == N && prev_pos.size(1) == 2,
                "prev_pos must have shape (N, 2)");
    TORCH_CHECK(prev_heading.dim() == 1 && prev_heading.size(0) == N,
                "prev_heading must have shape (N,)");
    TORCH_CHECK(cos_f32.dim() == 1 && cos_f32.size(0) == N, "cos_f32 shape mismatch");
    TORCH_CHECK(sin_f32.dim() == 1 && sin_f32.size(0) == N, "sin_f32 shape mismatch");
    TORCH_CHECK(agent_types.dim() == 1 && agent_types.size(0) == N, "agent_types shape mismatch");
    TORCH_CHECK(token_pos.dim() == 3 && token_pos.size(0) == N &&
                token_pos.size(1) == num_tokens && token_pos.size(2) == 2,
                "token_pos must have shape (N, num_tokens, 2)");
    TORCH_CHECK(token_heading.dim() == 2 && token_heading.size(0) == N &&
                token_heading.size(1) == num_tokens,
                "token_heading must have shape (N, num_tokens)");

    std::shared_ptr<const MotionKdTree> trees[3] = {
        get_motion_kd_by_handle(handle_veh, -1),
        get_motion_kd_by_handle(handle_ped, -1),
        get_motion_kd_by_handle(handle_cyc, -1),
    };
    TORCH_CHECK(trees[0] && trees[1] && trees[2] &&
                trees[0]->K > 0 && trees[1]->K > 0 && trees[2]->K > 0,
                "match_tokens_multi_type_step_update_cpu requires non-empty prepared handles for veh/ped/cyc");
    if (N == 0) return;

    auto cur_x_c = cur_x.contiguous();
    auto cur_y_c = cur_y.contiguous();
    auto cos_cur_c = cos_cur.contiguous();
    auto sin_cur_c = sin_cur.contiguous();
    auto cos_c = cos_f32.contiguous();
    auto sin_c = sin_f32.contiguous();
    auto vp_c = valid_prev.contiguous();
    auto at_c = agent_types.contiguous();

    const int64_t row_off = is_2d ? (step_idx * N) : 0;
    const float* curx_ptr = cur_x_c.data_ptr<float>() + row_off;
    const float* cury_ptr = cur_y_c.data_ptr<float>() + row_off;
    const float* cosc_ptr = cos_cur_c.data_ptr<float>() + row_off;
    const float* sinc_ptr = sin_cur_c.data_ptr<float>() + row_off;
    const bool* vp_ptr = vp_c.data_ptr<bool>() + row_off;

    const bool can_skip_repeat = (is_2d && step_idx > 0);
    const int64_t prev_off = can_skip_repeat ? ((step_idx - 1) * N) : 0;
    const float* curx_prev = can_skip_repeat ? (cur_x_c.data_ptr<float>() + prev_off) : nullptr;
    const float* cury_prev = can_skip_repeat ? (cur_y_c.data_ptr<float>() + prev_off) : nullptr;
    const float* cosc_prev = can_skip_repeat ? (cos_cur_c.data_ptr<float>() + prev_off) : nullptr;
    const float* sinc_prev = can_skip_repeat ? (sin_cur_c.data_ptr<float>() + prev_off) : nullptr;
    const bool* vp_prev = can_skip_repeat ? (vp_c.data_ptr<bool>() + prev_off) : nullptr;

    float* ppos_ptr = prev_pos.data_ptr<float>();
    float* phead_ptr = prev_heading.data_ptr<float>();
    const float* cos_ptr = cos_c.data_ptr<float>();
    const float* sin_ptr = sin_c.data_ptr<float>();
    const int64_t* at_ptr = at_c.data_ptr<int64_t>();
    int64_t* tidx_ptr = token_indices.data_ptr<int64_t>();
    float* tpos_ptr = token_pos.data_ptr<float>();
    float* thead_ptr = token_heading.data_ptr<float>();

    constexpr float hl = 2.4f;
    constexpr float hw = 1.0f;

    for (int64_t n = 0; n < N; ++n) {
        const int64_t raw_ty = at_ptr[n];
        const int64_t slot = n * num_tokens + step_idx;
        if (raw_ty > 2) {
            tidx_ptr[slot] = 0;
            tpos_ptr[slot * 2 + 0] = 0.0f;
            tpos_ptr[slot * 2 + 1] = 0.0f;
            thead_ptr[slot] = 0.0f;
            continue;
        }
        const int64_t ty = (raw_ty < 0) ? 0 : raw_ty;
        const MotionKdTree& tree = *trees[ty];

        // Exact float32 NEP-50 corner coordinates matching NumPy 2.x (cur_x + 2.4*cos_cur - 1.0*sin_cur)
        // before widening to float64 for local frame rotation
        const float cx = curx_ptr[n];
        const float cy = cury_ptr[n];
        const float cc = cosc_ptr[n];
        const float sc = sinc_ptr[n];

        // Bit-exact step-repeat fast path: when step s-1 did not advance prev_pos/prev_heading
        // (!vp_prev[n]) and (cx, cy, cc, sc) are identical to step s-1, all 8 query corners
        // and the matched token are guaranteed bit-for-bit identical (skips ~45% of all queries!).
        if (can_skip_repeat && !vp_prev[n] &&
            cx == curx_prev[n] && cy == cury_prev[n] &&
            cc == cosc_prev[n] && sc == sinc_prev[n]) {
            const int64_t prev_slot = slot - 1;
            const int64_t k = tidx_ptr[prev_slot];
            if (k >= 0 && k < tree.K) {
                tidx_ptr[slot] = k;
                tpos_ptr[slot * 2 + 0] = tpos_ptr[prev_slot * 2 + 0];
                tpos_ptr[slot * 2 + 1] = tpos_ptr[prev_slot * 2 + 1];
                thead_ptr[slot] = thead_ptr[prev_slot];
                if (vp_ptr[n]) {
                    const double px = static_cast<double>(ppos_ptr[n * 2 + 0]);
                    const double py = static_cast<double>(ppos_ptr[n * 2 + 1]);
                    const double ct = static_cast<double>(cos_ptr[n]);
                    const double st = static_cast<double>(sin_ptr[n]);
                    const double* ck = tree.cb_raw.data() + k * 8;
                    const double mw_x0 = ck[0] * ct - ck[1] * st + px, mw_y0 = ck[0] * st + ck[1] * ct + py;
                    const double mw_x1 = ck[2] * ct - ck[3] * st + px, mw_y1 = ck[2] * st + ck[3] * ct + py;
                    const double mw_x2 = ck[4] * ct - ck[5] * st + px, mw_y2 = ck[4] * st + ck[5] * ct + py;
                    const double mw_x3 = ck[6] * ct - ck[7] * st + px, mw_y3 = ck[6] * st + ck[7] * ct + py;
                    ppos_ptr[n * 2 + 0] = static_cast<float>(((mw_x0 + mw_x1) + (mw_x2 + mw_x3)) / 4.0);
                    ppos_ptr[n * 2 + 1] = static_cast<float>(((mw_y0 + mw_y1) + (mw_y2 + mw_y3)) / 4.0);
                    phead_ptr[n] = static_cast<float>(std::atan2(mw_y0 - mw_y3, mw_x0 - mw_x3));
                }
                continue;
            }
        }

        const float hl_c = hl * cc;
        const float hl_s = hl * sc;
        const float hw_s = hw * sc;
        const float hw_c = hw * cc;

        const double px = static_cast<double>(ppos_ptr[n * 2 + 0]);
        const double py = static_cast<double>(ppos_ptr[n * 2 + 1]);
        const double ct = static_cast<double>(cos_ptr[n]);
        const double st = static_cast<double>(sin_ptr[n]);

        const double dx0 = static_cast<double>((cx + hl_c) - hw_s) - px;
        const double dy0 = static_cast<double>((cy + hl_s) + hw_c) - py;
        const double dx1 = static_cast<double>((cx + hl_c) + hw_s) - px;
        const double dy1 = static_cast<double>((cy + hl_s) - hw_c) - py;
        const double dx2 = static_cast<double>((cx - hl_c) + hw_s) - px;
        const double dy2 = static_cast<double>((cy - hl_s) - hw_c) - py;
        const double dx3 = static_cast<double>((cx - hl_c) - hw_s) - px;
        const double dy3 = static_cast<double>((cy - hl_s) + hw_c) - py;

        const double qx0 = dx0 * ct + dy0 * st, qy0 = -dx0 * st + dy0 * ct;
        const double qx1 = dx1 * ct + dy1 * st, qy1 = -dx1 * st + dy1 * ct;
        const double qx2 = dx2 * ct + dy2 * st, qy2 = -dx2 * st + dy2 * ct;
        const double qx3 = dx3 * ct + dy3 * st, qy3 = -dx3 * st + dy3 * ct;

        const int64_t seed_k = (step_idx > 0) ? tidx_ptr[slot - 1] : -1;
        const int64_t k = match_single_motion_query(qx0, qy0, qx1, qy1, qx2, qy2, qx3, qy3, tree, seed_k);
        tidx_ptr[slot] = k;

        const double* ck = tree.cb_raw.data() + k * 8;
        const double mw_x0 = ck[0] * ct - ck[1] * st + px, mw_y0 = ck[0] * st + ck[1] * ct + py;
        const double mw_x1 = ck[2] * ct - ck[3] * st + px, mw_y1 = ck[2] * st + ck[3] * ct + py;
        const double mw_x2 = ck[4] * ct - ck[5] * st + px, mw_y2 = ck[4] * st + ck[5] * ct + py;
        const double mw_x3 = ck[6] * ct - ck[7] * st + px, mw_y3 = ck[6] * st + ck[7] * ct + py;

        const float f0x = static_cast<float>(mw_x0), f0y = static_cast<float>(mw_y0);
        const float f1x = static_cast<float>(mw_x1), f1y = static_cast<float>(mw_y1);
        const float f2x = static_cast<float>(mw_x2), f2y = static_cast<float>(mw_y2);
        const float f3x = static_cast<float>(mw_x3), f3y = static_cast<float>(mw_y3);

        tpos_ptr[slot * 2 + 0] = (((f0x + f1x) + f2x) + f3x) * 0.25f;
        tpos_ptr[slot * 2 + 1] = (((f0y + f1y) + f2y) + f3y) * 0.25f;
        thead_ptr[slot] = std::atan2(f0y - f3y, f0x - f3x);

        if (vp_ptr[n]) {
            ppos_ptr[n * 2 + 0] = static_cast<float>(((mw_x0 + mw_x1) + (mw_x2 + mw_x3)) / 4.0);
            ppos_ptr[n * 2 + 1] = static_cast<float>(((mw_y0 + mw_y1) + (mw_y2 + mw_y3)) / 4.0);
            phead_ptr[n] = static_cast<float>(std::atan2(mw_y0 - mw_y3, mw_x0 - mw_x3));
        }
    }
}

// Single-thread C++ helper: centers positions in-place, builds token_valid (N, num_tokens),
// and computes SMART agent category (3=pred target up to max_pred closest to SDC, 5=SDC, 0=bg).
// Eliminates PyTorch OpenMP barriers on small per-map tensors (100% bit-exact).
std::tuple<torch::Tensor, torch::Tensor> finalize_agent_metadata_cpu(
        torch::Tensor positions,
        torch::Tensor valid_masks,
        torch::Tensor center_pos,
        int64_t sdc_index,
        int64_t num_historical_steps,
        int64_t shift,
        int64_t max_pred_agents) {
    TORCH_CHECK(positions.device().is_cpu() && valid_masks.device().is_cpu() && center_pos.device().is_cpu(),
                "finalize_agent_metadata_cpu expects CPU tensors");
    TORCH_CHECK(positions.is_contiguous() && valid_masks.is_contiguous() && center_pos.is_contiguous(),
                "finalize_agent_metadata_cpu expects contiguous tensors");
    TORCH_CHECK(positions.scalar_type() == torch::kFloat32 && center_pos.scalar_type() == torch::kFloat32 &&
                valid_masks.scalar_type() == torch::kBool,
                "finalize_agent_metadata_cpu dtype mismatch");
    TORCH_CHECK(positions.dim() == 3 && positions.size(2) == 2, "positions must have shape (N, T, 2)");
    const int64_t N = positions.size(0);
    const int64_t T = positions.size(1);
    TORCH_CHECK(valid_masks.dim() == 2 && valid_masks.size(0) == N && valid_masks.size(1) == T,
                "valid_masks must have shape (N, T)");
    TORCH_CHECK(center_pos.dim() == 1 && center_pos.size(0) == 2, "center_pos must have shape (2,)");
    TORCH_CHECK(shift >= 1 && num_historical_steps >= 1 && num_historical_steps <= T && max_pred_agents >= 0,
                "Invalid finalize_agent_metadata_cpu parameters");

    const int64_t num_tokens = (T > 0) ? ((T - 1) / shift) : 0;
    auto token_valid = torch::empty({N, num_tokens}, torch::TensorOptions().dtype(torch::kBool));
    auto category = torch::empty({N}, torch::TensorOptions().dtype(torch::kInt64));
    if (N == 0) {
        return {token_valid, category};
    }

    float* pos_p = positions.data_ptr<float>();
    const bool* vm_p = valid_masks.data_ptr<bool>();
    const float cpx = center_pos.data_ptr<float>()[0];
    const float cpy = center_pos.data_ptr<float>()[1];
    bool* tv_p = token_valid.data_ptr<bool>();
    int64_t* cat_p = category.data_ptr<int64_t>();

    const int64_t n_pts = N * T;
    for (int64_t i = 0; i < n_pts; ++i) {
        pos_p[i * 2 + 0] -= cpx;
        pos_p[i * 2 + 1] -= cpy;
    }

    int64_t pred_cnt = 0;
    std::vector<int64_t> cand_ids;
    cand_ids.reserve(static_cast<size_t>(N));
    for (int64_t n = 0; n < N; ++n) {
        const bool* vn = vm_p + n * T;
        bool* tvn = tv_p + n * num_tokens;
        for (int64_t s = 0; s < num_tokens; ++s) {
            tvn[s] = vn[(s + 1) * shift] && vn[s * shift];
        }
        bool has_fut = false;
        if (n != sdc_index) {
            for (int64_t t = num_historical_steps; t < T; ++t) {
                if (vn[t]) { has_fut = true; break; }
            }
        }
        cat_p[n] = has_fut ? 3 : 0;
        if (has_fut) {
            ++pred_cnt;
            cand_ids.push_back(n);
        }
    }

    if (pred_cnt > max_pred_agents) {
        const int64_t sdc_i = std::max<int64_t>(0, std::min<int64_t>(sdc_index, N - 1));
        const int64_t t_ref = num_historical_steps - 1;
        const float sx = pos_p[(sdc_i * T + t_ref) * 2 + 0];
        const float sy = pos_p[(sdc_i * T + t_ref) * 2 + 1];
        std::vector<std::pair<float, int64_t>> dists(static_cast<size_t>(pred_cnt));
        for (int64_t k = 0; k < pred_cnt; ++k) {
            const int64_t n = cand_ids[static_cast<size_t>(k)];
            const float dx = pos_p[(n * T + t_ref) * 2 + 0] - sx;
            const float dy = pos_p[(n * T + t_ref) * 2 + 1] - sy;
            dists[static_cast<size_t>(k)] = {std::sqrt(dx * dx + dy * dy), n};
            cat_p[n] = 0;
        }
        if (max_pred_agents > 0) {
            std::stable_sort(dists.begin(), dists.end(),
                [](const auto& a, const auto& b) {
                    if (std::isnan(a.first)) return false;
                    if (std::isnan(b.first)) return true;
                    return a.first < b.first;
                });
            const int64_t keep = std::min<int64_t>(max_pred_agents, pred_cnt);
            for (int64_t k = 0; k < keep; ++k) {
                cat_p[dists[static_cast<size_t>(k)].second] = 3;
            }
        }
    }
    if (sdc_index >= 0 && sdc_index < N) {
        cat_p[sdc_index] = 5;
    }
    return {token_valid, category};
}

void center_positions_inplace_cpu(torch::Tensor positions, torch::Tensor center_pos) {
    TORCH_CHECK(positions.device().is_cpu() && center_pos.device().is_cpu(),
                "center_positions_inplace_cpu expects CPU tensors");
    TORCH_CHECK(positions.is_contiguous() && center_pos.is_contiguous(),
                "center_positions_inplace_cpu expects contiguous tensors");
    TORCH_CHECK(positions.scalar_type() == torch::kFloat32 && center_pos.scalar_type() == torch::kFloat32,
                "center_positions_inplace_cpu expects float32 tensors");
    TORCH_CHECK(positions.dim() >= 2 && positions.size(-1) == 2,
                "positions must have shape (..., 2)");
    TORCH_CHECK(center_pos.dim() == 1 && center_pos.size(0) == 2,
                "center_pos must have shape (2,)");
    const int64_t n_pts = positions.numel() / 2;
    if (n_pts == 0) return;
    float* p = positions.data_ptr<float>();
    const float cx = center_pos.data_ptr<float>()[0];
    const float cy = center_pos.data_ptr<float>()[1];
    for (int64_t i = 0; i < n_pts; ++i) {
        p[i * 2 + 0] -= cx;
        p[i * 2 + 1] -= cy;
    }
}

void clean_agent_trajectories_cpu(
        torch::Tensor positions,
        torch::Tensor headings,
        torch::Tensor velocities,
        torch::Tensor valid_masks,
        torch::Tensor center_pos) {
    TORCH_CHECK(positions.device().is_cpu() && headings.device().is_cpu() &&
                velocities.device().is_cpu() && valid_masks.device().is_cpu() &&
                center_pos.device().is_cpu(),
                "clean_agent_trajectories_cpu expects CPU tensors");
    TORCH_CHECK(positions.is_contiguous() && headings.is_contiguous() &&
                velocities.is_contiguous() && valid_masks.is_contiguous() &&
                center_pos.is_contiguous(),
                "clean_agent_trajectories_cpu expects contiguous tensors");
    TORCH_CHECK(positions.scalar_type() == torch::kFloat32 &&
                headings.scalar_type() == torch::kFloat32 &&
                velocities.scalar_type() == torch::kFloat32 &&
                center_pos.scalar_type() == torch::kFloat32 &&
                valid_masks.scalar_type() == torch::kBool,
                "clean_agent_trajectories_cpu dtype mismatch");
    TORCH_CHECK(positions.dim() == 3 && positions.size(2) == 2,
                "positions must have shape (N, T, 2)");
    const int64_t N = positions.size(0);
    const int64_t T = positions.size(1);
    TORCH_CHECK(headings.dim() == 2 && headings.size(0) == N && headings.size(1) == T,
                "headings must have shape (N, T)");
    TORCH_CHECK(velocities.dim() == 3 && velocities.size(0) == N &&
                velocities.size(1) == T && velocities.size(2) == 2,
                "velocities must have shape (N, T, 2)");
    TORCH_CHECK(valid_masks.dim() == 2 && valid_masks.size(0) == N && valid_masks.size(1) == T,
                "valid_masks must have shape (N, T)");
    TORCH_CHECK(center_pos.dim() == 1 && center_pos.size(0) == 2,
                "center_pos must have shape (2,)");

    if (N == 0 || T == 0) {
        return;
    }

    float* pos_p = positions.data_ptr<float>();
    float* head_p = headings.data_ptr<float>();
    float* vel_p = velocities.data_ptr<float>();
    const bool* val_p = valid_masks.data_ptr<bool>();
    const float cpx = center_pos.data_ptr<float>()[0];
    const float cpy = center_pos.data_ptr<float>()[1];
    constexpr double kTwoPi = 2.0 * 3.14159265358979323846;

    for (int64_t n = 0; n < N; ++n) {
        float* pn = pos_p + n * T * 2;
        float* hn = head_p + n * T;
        float* vn = vel_p + n * T * 2;
        const bool* mn = val_p + n * T;

        int64_t first_v = -1;
        for (int64_t t = 0; t < T; ++t) {
            if (mn[t]) {
                first_v = t;
                break;
            }
        }
        if (first_v < 0) {
            for (int64_t t = 0; t < T; ++t) {
                pn[t * 2 + 0] = cpx;
                pn[t * 2 + 1] = cpy;
            }
            continue;
        }
        // Backfill steps before first valid
        const float fx = pn[first_v * 2 + 0], fy = pn[first_v * 2 + 1];
        const float fh = hn[first_v];
        const float fvx = vn[first_v * 2 + 0], fvy = vn[first_v * 2 + 1];
        for (int64_t t = 0; t < first_v; ++t) {
            pn[t * 2 + 0] = fx; pn[t * 2 + 1] = fy;
            hn[t] = fh;
            vn[t * 2 + 0] = fvx; vn[t * 2 + 1] = fvy;
        }
        // Forward-fill invalid steps + clean >1.0 rad heading jumps on valid steps
        // Track last_raw_h so invalid steps keep exact parity with fill-then-clean order.
        int64_t last_v = first_v;
        float prev_h = fh;
        float last_raw_h = fh;
        for (int64_t t = first_v + 1; t < T; ++t) {
            if (mn[t]) {
                last_v = t;
                const float cur_h = hn[t];
                last_raw_h = cur_h;
                double hdiff = std::fmod(std::fabs(static_cast<double>(static_cast<float>(cur_h - prev_h))), kTwoPi);
                const double alt = kTwoPi - hdiff;
                if (alt < hdiff) hdiff = alt;
                if (hdiff > 1.0) {
                    hn[t] = prev_h;
                } else {
                    prev_h = cur_h;
                }
            } else {
                pn[t * 2 + 0] = pn[last_v * 2 + 0];
                pn[t * 2 + 1] = pn[last_v * 2 + 1];
                hn[t] = last_raw_h;
                vn[t * 2 + 0] = vn[last_v * 2 + 0];
                vn[t * 2 + 1] = vn[last_v * 2 + 1];
            }
        }
    }
}

std::vector<torch::Tensor> read_binary_scenario_tensors_cpu(
        const std::string& filepath,
        int64_t T) {
    TORCH_CHECK(T >= 1, "T must be >= 1, got ", T);
    FILE* f = std::fopen(filepath.c_str(), "rb");
    TORCH_CHECK(f != nullptr, "Failed to open binary scenario file: ", filepath);
    if (std::fseek(f, 0, SEEK_END) != 0) {
        std::fclose(f);
        TORCH_CHECK(false, "fseek failed on: ", filepath);
    }
    const long fsize_l = std::ftell(f);
    if (fsize_l <= 0) {
        std::fclose(f);
        TORCH_CHECK(false, "Empty or unreadable binary scenario file: ", filepath);
    }
    std::rewind(f);
    struct ObjSpan {
        int32_t type;
        int32_t array_size;
        const uint8_t* floats_ptr;
        const uint8_t* valid_ptr;
        float width, length, height;
    };
    struct ReadBinScratch {
        std::vector<uint8_t> buf;
        std::vector<ObjSpan> all_objs;
        std::vector<int32_t> kept_indices;
        std::vector<float> px_vec;
        std::vector<float> py_vec;
        std::vector<int64_t> off_vec;
        std::vector<int64_t> rtype_vec;
        std::vector<int64_t> pltype_vec;
    };
    thread_local ReadBinScratch rbs;
    rbs.buf.resize(static_cast<size_t>(fsize_l));
    const size_t nread = std::fread(rbs.buf.data(), 1, rbs.buf.size(), f);
    std::fclose(f);
    TORCH_CHECK(nread == rbs.buf.size(), "Short read on binary scenario file: ", filepath);

    const uint8_t* p = rbs.buf.data();
    const uint8_t* end = p + rbs.buf.size();
    auto read_bytes = [&](void* dst, size_t n) {
        TORCH_CHECK(static_cast<size_t>(end - p) >= n, "Truncated binary scenario file: ", filepath);
        std::memcpy(dst, p, n);
        p += n;
    };
    auto skip_bytes = [&](size_t n) {
        TORCH_CHECK(static_cast<size_t>(end - p) >= n, "Truncated binary scenario file: ", filepath);
        p += n;
    };

    int32_t sdc_track_index = 0, num_tracks = 0;
    read_bytes(&sdc_track_index, 4);
    read_bytes(&num_tracks, 4);
    TORCH_CHECK(num_tracks >= 0, "Negative num_tracks in ", filepath);
    skip_bytes(static_cast<size_t>(num_tracks) * 4);

    int32_t num_objects = 0, num_roads = 0;
    read_bytes(&num_objects, 4);
    read_bytes(&num_roads, 4);
    TORCH_CHECK(num_objects >= 0 && num_roads >= 0, "Negative entity counts in ", filepath);

    rbs.all_objs.clear();
    rbs.all_objs.reserve(static_cast<size_t>(num_objects));
    rbs.kept_indices.clear();
    rbs.kept_indices.reserve(static_cast<size_t>(num_objects));

    for (int32_t i = 0; i < num_objects; ++i) {
        int32_t hdr[4];
        read_bytes(hdr, 16);
        const int32_t obj_type = hdr[1];
        const int32_t array_size = hdr[3];
        TORCH_CHECK(array_size >= 0, "Negative object array_size in ", filepath);
        const size_t nbytes = static_cast<size_t>(array_size) * 4;
        const uint8_t* floats_ptr = p;
        skip_bytes(7 * nbytes);
        const uint8_t* valid_ptr = p;
        skip_bytes(nbytes);
        float dims[6];
        int32_t flags[2];
        read_bytes(dims, 24);
        read_bytes(flags, 8);
        const int32_t num_exit_lanes = flags[1];
        TORCH_CHECK(num_exit_lanes >= 0, "Negative num_exit_lanes in ", filepath);
        skip_bytes(static_cast<size_t>(num_exit_lanes) * 4);

        rbs.all_objs.push_back({obj_type, array_size, floats_ptr, valid_ptr, dims[0], dims[1], dims[2]});
        if (obj_type == 1 || obj_type == 2 || obj_type == 3) {
            rbs.kept_indices.push_back(i);
        }
    }

    int64_t new_sdc_idx = 0;
    if (rbs.kept_indices.empty()) {
        if (num_objects > 0) {
            const int32_t fb = (sdc_track_index >= 0 && sdc_track_index < num_objects) ? sdc_track_index : 0;
            rbs.kept_indices.push_back(fb);
        }
        new_sdc_idx = 0;
    } else {
        auto it = std::find(rbs.kept_indices.begin(), rbs.kept_indices.end(), sdc_track_index);
        new_sdc_idx = (it != rbs.kept_indices.end()) ? static_cast<int64_t>(it - rbs.kept_indices.begin()) : 0;
    }

    // Use torch::empty (zero PyTorch OpenMP barrier overhead!) and only zero any [tmax, T) tail.
    const int64_t N = static_cast<int64_t>(rbs.kept_indices.size());
    auto pos_t = torch::empty({N, T, 2}, torch::TensorOptions().dtype(torch::kFloat32));
    auto head_t = torch::empty({N, T}, torch::TensorOptions().dtype(torch::kFloat32));
    auto vel_t = torch::empty({N, T, 2}, torch::TensorOptions().dtype(torch::kFloat32));
    auto valid_t = torch::empty({N, T}, torch::TensorOptions().dtype(torch::kBool));
    auto type_t = torch::empty({N}, torch::TensorOptions().dtype(torch::kInt64));
    auto shape_t = torch::empty({N, T, 3}, torch::TensorOptions().dtype(torch::kFloat32));
    auto sdc_t = torch::empty({1}, torch::TensorOptions().dtype(torch::kInt64));
    sdc_t.data_ptr<int64_t>()[0] = new_sdc_idx;

    float* pos_p = pos_t.data_ptr<float>();
    float* head_p = head_t.data_ptr<float>();
    float* vel_p = vel_t.data_ptr<float>();
    bool* valid_p = valid_t.data_ptr<bool>();
    int64_t* type_p = type_t.data_ptr<int64_t>();
    float* shape_p = shape_t.data_ptr<float>();

    for (int64_t i = 0; i < N; ++i) {
        const ObjSpan& o = rbs.all_objs[static_cast<size_t>(rbs.kept_indices[static_cast<size_t>(i)])];
        const int64_t asz = static_cast<int64_t>(o.array_size);
        const int64_t tmax = std::min(asz, T);
        const float* tx = reinterpret_cast<const float*>(o.floats_ptr);
        const float* ty = tx + asz;
        const float* tvx = tx + 3 * asz;
        const float* tvy = tx + 4 * asz;
        const float* thd = tx + 6 * asz;
        const int32_t* tvl = reinterpret_cast<const int32_t*>(o.valid_ptr);

        float* p_dst = pos_p + i * T * 2;
        float* h_dst = head_p + i * T;
        float* v_dst = vel_p + i * T * 2;
        bool* m_dst = valid_p + i * T;
        for (int64_t t = 0; t < tmax; ++t) {
            p_dst[t * 2 + 0] = tx[t];
            p_dst[t * 2 + 1] = ty[t];
            h_dst[t] = thd[t];
            v_dst[t * 2 + 0] = tvx[t];
            v_dst[t * 2 + 1] = tvy[t];
            m_dst[t] = (tvl[t] != 0);
        }
        if (tmax < T) {
            const size_t tail = static_cast<size_t>(T - tmax);
            std::memset(p_dst + tmax * 2, 0, tail * 2 * sizeof(float));
            std::memset(h_dst + tmax, 0, tail * sizeof(float));
            std::memset(v_dst + tmax * 2, 0, tail * 2 * sizeof(float));
            std::memset(m_dst + tmax, 0, tail * sizeof(bool));
        }
        type_p[i] = static_cast<int64_t>(o.type - 1);
        float* s_dst = shape_p + i * T * 3;
        for (int64_t t = 0; t < T; ++t) {
            s_dst[t * 3 + 0] = o.width;
            s_dst[t * 3 + 1] = o.length;
            s_dst[t * 3 + 2] = o.height;
        }
    }

    // Parse roads directly into flat concatenated arrays using thread_local scratch
    rbs.px_vec.clear();
    rbs.py_vec.clear();
    rbs.off_vec.clear();
    rbs.rtype_vec.clear();
    rbs.pltype_vec.clear();
    if (rbs.px_vec.capacity() < 4096) rbs.px_vec.reserve(4096);
    if (rbs.py_vec.capacity() < 4096) rbs.py_vec.reserve(4096);
    rbs.off_vec.reserve(static_cast<size_t>(num_roads) + 1);
    rbs.rtype_vec.reserve(static_cast<size_t>(num_roads));
    rbs.pltype_vec.reserve(static_cast<size_t>(num_roads));
    rbs.off_vec.push_back(0);

    for (int32_t r = 0; r < num_roads; ++r) {
        int32_t hdr[4];
        read_bytes(hdr, 16);
        const int32_t road_type = hdr[1];
        const int32_t array_size = hdr[3];
        TORCH_CHECK(array_size >= 0, "Negative road array_size in ", filepath);
        const size_t nbytes = static_cast<size_t>(array_size) * 4;
        const uint8_t* coords_ptr = p;
        skip_bytes(3 * nbytes);
        skip_bytes(28);
        int32_t num_exit_lanes = 0;
        read_bytes(&num_exit_lanes, 4);
        TORCH_CHECK(num_exit_lanes >= 0, "Negative road num_exit_lanes in ", filepath);
        skip_bytes(static_cast<size_t>(num_exit_lanes) * 4);

        int64_t pl_type = -1;
        if (road_type == 4) pl_type = 0;
        else if (road_type == 5) pl_type = 1;
        else if (road_type == 6) pl_type = 2;
        else if (road_type == 8) pl_type = 3;
        if (pl_type < 0) continue;

        if (array_size > 0) {
            const float* rx = reinterpret_cast<const float*>(coords_ptr);
            const float* ry = rx + array_size;
            const size_t old_sz = rbs.px_vec.size();
            rbs.px_vec.resize(old_sz + static_cast<size_t>(array_size));
            rbs.py_vec.resize(old_sz + static_cast<size_t>(array_size));
            std::memcpy(rbs.px_vec.data() + old_sz, rx, nbytes);
            std::memcpy(rbs.py_vec.data() + old_sz, ry, nbytes);
        }
        rbs.off_vec.push_back(static_cast<int64_t>(rbs.px_vec.size()));
        rbs.rtype_vec.push_back(std::min<int64_t>(road_type, 16));
        rbs.pltype_vec.push_back(pl_type);
    }

    const int64_t P = static_cast<int64_t>(rbs.px_vec.size());
    const int64_t R = static_cast<int64_t>(rbs.rtype_vec.size());
    auto px_t = torch::empty({P}, torch::TensorOptions().dtype(torch::kFloat32));
    auto py_t = torch::empty({P}, torch::TensorOptions().dtype(torch::kFloat32));
    auto off_t = torch::empty({R + 1}, torch::TensorOptions().dtype(torch::kInt64));
    auto rtype_t = torch::empty({R}, torch::TensorOptions().dtype(torch::kInt64));
    auto pltype_t = torch::empty({R}, torch::TensorOptions().dtype(torch::kInt64));
    if (P > 0) {
        std::memcpy(px_t.data_ptr<float>(), rbs.px_vec.data(), static_cast<size_t>(P) * sizeof(float));
        std::memcpy(py_t.data_ptr<float>(), rbs.py_vec.data(), static_cast<size_t>(P) * sizeof(float));
    }
    std::memcpy(off_t.data_ptr<int64_t>(), rbs.off_vec.data(), static_cast<size_t>(R + 1) * sizeof(int64_t));
    if (R > 0) {
        std::memcpy(rtype_t.data_ptr<int64_t>(), rbs.rtype_vec.data(), static_cast<size_t>(R) * sizeof(int64_t));
        std::memcpy(pltype_t.data_ptr<int64_t>(), rbs.pltype_vec.data(), static_cast<size_t>(R) * sizeof(int64_t));
    }
    if (rbs.buf.capacity() > 16 * 1024 * 1024) {
        std::vector<uint8_t>().swap(rbs.buf);
    }

    return {pos_t, head_t, vel_t, valid_t, type_t, shape_t, sdc_t, px_t, py_t, off_t, rtype_t, pltype_t};
}

// ============================================================================
// Exact 2D Segment AABB BVH for WOSAC CPU Road-Edge Signed Distance
// Matches map_metric_features._compute_signed_distance_to_flat_segments bit-for-bit.
// ============================================================================
// Explicit std::thread dynamic work-stealing helper for CPU-only batch kernels.
// Always joins all spawned threads before returning to Python (100% fork-safe,
// Fork-safe persistent spin+condvar C++ thread pool (zero per-call pthread_create/join,
// zero idle CPU, re-entrancy safe, exact std::exception_ptr propagation, independent of OMP).
#if BBX_CPP_HAVE_PTHREAD
static constexpr int64_t kBbxCppPoolMaxBg = 127;

static inline void bbx_cpp_cpu_pause() {
#if defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    __asm__ __volatile__("" ::: "memory");
#endif
}

using BbxCppTaskFn = void (*)(int64_t idx, int64_t tid, void* ctx);

struct alignas(64) BbxCppPoolWorker {
    pthread_mutex_t mutex;
    pthread_cond_t cond;
    pthread_t thread;
    std::atomic<uint64_t> target_gen{0};
    std::atomic<int> sleeping{0};
    std::atomic<int> shutdown{0};
    int64_t wid = 0;
};

struct alignas(64) BbxCppPoolSlice {
    std::atomic<int64_t> cur{0};
    int64_t end = 0;
};

struct BbxCppThreadPool {
    pthread_mutex_t dispatch_mutex = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_t done_mutex = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t done_cond = PTHREAD_COND_INITIALIZER;
    pthread_mutex_t exc_mutex = PTHREAD_MUTEX_INITIALIZER;
    int64_t num_spawned = 0;
    std::atomic<int> shutdown{0};
    int64_t n = 0;
    int64_t active_nt = 0;
    bool use_static_steal = false;
    BbxCppTaskFn fn = nullptr;
    void* ctx = nullptr;
    alignas(64) std::atomic<int64_t> next_idx{0};
    alignas(64) std::atomic<int64_t> remaining{0};
    std::exception_ptr first_exc = nullptr;
    BbxCppPoolSlice slices[kBbxCppPoolMaxBg + 1];
    BbxCppPoolWorker workers[kBbxCppPoolMaxBg];
};

static BbxCppThreadPool g_bbx_cpp_pool;
static pthread_once_t g_bbx_cpp_pool_once = PTHREAD_ONCE_INIT;
static thread_local bool g_bbx_in_cpp_pool_worker = false;

static void bbx_cpp_pool_atfork_prepare() {
    pthread_mutex_lock(&g_bbx_cpp_pool.dispatch_mutex);
    pthread_mutex_lock(&g_bbx_cpp_pool.done_mutex);
    pthread_mutex_lock(&g_bbx_cpp_pool.exc_mutex);
    for (int64_t k = 0; k < g_bbx_cpp_pool.num_spawned; ++k) {
        pthread_mutex_lock(&g_bbx_cpp_pool.workers[k].mutex);
    }
}

static void bbx_cpp_pool_atfork_parent() {
    for (int64_t k = g_bbx_cpp_pool.num_spawned - 1; k >= 0; --k) {
        pthread_mutex_unlock(&g_bbx_cpp_pool.workers[k].mutex);
    }
    pthread_mutex_unlock(&g_bbx_cpp_pool.exc_mutex);
    pthread_mutex_unlock(&g_bbx_cpp_pool.done_mutex);
    pthread_mutex_unlock(&g_bbx_cpp_pool.dispatch_mutex);
}

static void bbx_cpp_pool_atfork_child() {
    pthread_mutex_init(&g_bbx_cpp_pool.dispatch_mutex, nullptr);
    pthread_mutex_init(&g_bbx_cpp_pool.done_mutex, nullptr);
    pthread_cond_init(&g_bbx_cpp_pool.done_cond, nullptr);
    pthread_mutex_init(&g_bbx_cpp_pool.exc_mutex, nullptr);
    const int64_t prev = g_bbx_cpp_pool.num_spawned;
    for (int64_t k = 0; k < prev; ++k) {
        pthread_mutex_init(&g_bbx_cpp_pool.workers[k].mutex, nullptr);
        pthread_cond_init(&g_bbx_cpp_pool.workers[k].cond, nullptr);
        g_bbx_cpp_pool.workers[k].target_gen.store(0, std::memory_order_relaxed);
        g_bbx_cpp_pool.workers[k].sleeping.store(0, std::memory_order_relaxed);
        g_bbx_cpp_pool.workers[k].shutdown.store(0, std::memory_order_relaxed);
    }
    g_bbx_cpp_pool.num_spawned = 0;
    g_bbx_cpp_pool.shutdown.store(0, std::memory_order_relaxed);
    g_bbx_cpp_pool.next_idx.store(0, std::memory_order_relaxed);
    g_bbx_cpp_pool.remaining.store(0, std::memory_order_relaxed);
    g_bbx_cpp_pool.first_exc = nullptr;
    g_bbx_in_cpp_pool_worker = false;
}

static void bbx_cpp_pool_shutdown_atexit() {
    pthread_mutex_lock(&g_bbx_cpp_pool.dispatch_mutex);
    g_bbx_cpp_pool.shutdown.store(1, std::memory_order_release);
    const int64_t spawned = g_bbx_cpp_pool.num_spawned;
    for (int64_t k = 0; k < spawned; ++k) {
        BbxCppPoolWorker* w = &g_bbx_cpp_pool.workers[k];
        pthread_mutex_lock(&w->mutex);
        w->shutdown.store(1, std::memory_order_seq_cst);
        pthread_cond_signal(&w->cond);
        pthread_mutex_unlock(&w->mutex);
    }
    for (int64_t k = 0; k < spawned; ++k) {
        pthread_join(g_bbx_cpp_pool.workers[k].thread, nullptr);
    }
    g_bbx_cpp_pool.num_spawned = 0;
    pthread_mutex_unlock(&g_bbx_cpp_pool.dispatch_mutex);
}

static void bbx_cpp_pool_init_once() {
    pthread_atfork(bbx_cpp_pool_atfork_prepare, bbx_cpp_pool_atfork_parent, bbx_cpp_pool_atfork_child);
    std::atexit(bbx_cpp_pool_shutdown_atexit);
}

static inline void bbx_cpp_pool_run_worker(int64_t wid) {
    const int64_t n = g_bbx_cpp_pool.n;
    const BbxCppTaskFn fn = g_bbx_cpp_pool.fn;
    void* ctx = g_bbx_cpp_pool.ctx;
    try {
        if (g_bbx_cpp_pool.use_static_steal) {
            const int64_t nt_eff = g_bbx_cpp_pool.active_nt;
            const int64_t own_end = g_bbx_cpp_pool.slices[wid].end;
            while (true) {
                const int64_t i = g_bbx_cpp_pool.slices[wid].cur.fetch_add(1, std::memory_order_relaxed);
                if (i >= own_end) break;
                fn(i, wid, ctx);
            }
            for (int64_t off = 1; off < nt_eff; ++off) {
                int64_t v = wid + off;
                if (v >= nt_eff) v -= nt_eff;
                const int64_t vend = g_bbx_cpp_pool.slices[v].end;
                while (g_bbx_cpp_pool.slices[v].cur.load(std::memory_order_relaxed) < vend) {
                    const int64_t i = g_bbx_cpp_pool.slices[v].cur.fetch_add(1, std::memory_order_relaxed);
                    if (i >= vend) break;
                    fn(i, wid, ctx);
                }
            }
        } else {
            while (true) {
                const int64_t i = g_bbx_cpp_pool.next_idx.fetch_add(1, std::memory_order_relaxed);
                if (i >= n) break;
                fn(i, wid, ctx);
            }
        }
    } catch (...) {
        pthread_mutex_lock(&g_bbx_cpp_pool.exc_mutex);
        if (!g_bbx_cpp_pool.first_exc) {
            g_bbx_cpp_pool.first_exc = std::current_exception();
        }
        pthread_mutex_unlock(&g_bbx_cpp_pool.exc_mutex);
    }
}

static void* bbx_cpp_pool_worker_main(void* arg) {
    BbxCppPoolWorker* w = static_cast<BbxCppPoolWorker*>(arg);
    const int64_t wid = w->wid;
    uint64_t seen_gen = 0;
    g_bbx_in_cpp_pool_worker = true;

    while (true) {
        uint64_t gen = w->target_gen.load(std::memory_order_acquire);
        if (gen == seen_gen && !w->shutdown.load(std::memory_order_acquire)) {
            for (int spin = 0; spin < 4000; ++spin) {
                bbx_cpp_cpu_pause();
                gen = w->target_gen.load(std::memory_order_acquire);
                if (gen != seen_gen || w->shutdown.load(std::memory_order_acquire)) break;
            }
        }
        if (gen == seen_gen && !w->shutdown.load(std::memory_order_acquire)) {
            pthread_mutex_lock(&w->mutex);
            w->sleeping.store(1, std::memory_order_seq_cst);
            while ((gen = w->target_gen.load(std::memory_order_seq_cst)) == seen_gen &&
                   !w->shutdown.load(std::memory_order_seq_cst)) {
                pthread_cond_wait(&w->cond, &w->mutex);
            }
            w->sleeping.store(0, std::memory_order_relaxed);
            pthread_mutex_unlock(&w->mutex);
        }
        if (w->shutdown.load(std::memory_order_acquire)) break;
        seen_gen = gen;

        bbx_cpp_pool_run_worker(wid);
        if (g_bbx_cpp_pool.remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            pthread_mutex_lock(&g_bbx_cpp_pool.done_mutex);
            pthread_cond_signal(&g_bbx_cpp_pool.done_cond);
            pthread_mutex_unlock(&g_bbx_cpp_pool.done_mutex);
        }
    }
    return nullptr;
}

static void bbx_cpp_pool_dispatch(int64_t n, int64_t num_workers, bool use_static_steal, BbxCppTaskFn fn, void* ctx) {
    if (n <= 0) return;
    int64_t nt = std::max<int64_t>(1, std::min<int64_t>(num_workers, n));
    if (nt > kBbxCppPoolMaxBg + 1) nt = kBbxCppPoolMaxBg + 1;
    if (nt <= 1 || g_bbx_in_cpp_pool_worker) {
        for (int64_t i = 0; i < n; ++i) fn(i, 0, ctx);
        return;
    }

    pthread_once(&g_bbx_cpp_pool_once, bbx_cpp_pool_init_once);
    pthread_mutex_lock(&g_bbx_cpp_pool.dispatch_mutex);

    if (g_bbx_cpp_pool.shutdown.load(std::memory_order_acquire)) {
        pthread_mutex_unlock(&g_bbx_cpp_pool.dispatch_mutex);
        for (int64_t i = 0; i < n; ++i) fn(i, 0, ctx);
        return;
    }

    const int64_t want_bg = nt - 1;
    while (g_bbx_cpp_pool.num_spawned < want_bg) {
        const int64_t k = g_bbx_cpp_pool.num_spawned;
        BbxCppPoolWorker* w = &g_bbx_cpp_pool.workers[k];
        pthread_mutex_init(&w->mutex, nullptr);
        pthread_cond_init(&w->cond, nullptr);
        w->target_gen.store(0, std::memory_order_relaxed);
        w->sleeping.store(0, std::memory_order_relaxed);
        w->shutdown.store(0, std::memory_order_relaxed);
        w->wid = k + 1;
        if (pthread_create(&w->thread, nullptr, bbx_cpp_pool_worker_main, w) == 0) {
            g_bbx_cpp_pool.num_spawned++;
        } else {
            pthread_cond_destroy(&w->cond);
            pthread_mutex_destroy(&w->mutex);
            break;
        }
    }

    const int64_t active_bg = std::min<int64_t>(want_bg, g_bbx_cpp_pool.num_spawned);
    if (active_bg <= 0) {
        pthread_mutex_unlock(&g_bbx_cpp_pool.dispatch_mutex);
        for (int64_t i = 0; i < n; ++i) fn(i, 0, ctx);
        return;
    }

    const int64_t nt_eff = active_bg + 1;
    g_bbx_cpp_pool.n = n;
    g_bbx_cpp_pool.active_nt = nt_eff;
    g_bbx_cpp_pool.use_static_steal = use_static_steal;
    g_bbx_cpp_pool.fn = fn;
    g_bbx_cpp_pool.ctx = ctx;
    g_bbx_cpp_pool.first_exc = nullptr;
    if (use_static_steal) {
        for (int64_t t = 0; t < nt_eff; ++t) {
            g_bbx_cpp_pool.slices[t].cur.store((t * n) / nt_eff, std::memory_order_relaxed);
            g_bbx_cpp_pool.slices[t].end = ((t + 1) * n) / nt_eff;
        }
    }
    g_bbx_cpp_pool.next_idx.store(0, std::memory_order_relaxed);
    g_bbx_cpp_pool.remaining.store(active_bg, std::memory_order_release);

    for (int64_t k = 0; k < active_bg; ++k) {
        BbxCppPoolWorker* w = &g_bbx_cpp_pool.workers[k];
        w->target_gen.fetch_add(1, std::memory_order_seq_cst);
        if (w->sleeping.load(std::memory_order_seq_cst)) {
            pthread_mutex_lock(&w->mutex);
            pthread_cond_signal(&w->cond);
            pthread_mutex_unlock(&w->mutex);
        }
    }

    const bool prev_in_worker = g_bbx_in_cpp_pool_worker;
    g_bbx_in_cpp_pool_worker = true;
    bbx_cpp_pool_run_worker(0);
    g_bbx_in_cpp_pool_worker = prev_in_worker;

    if (g_bbx_cpp_pool.remaining.load(std::memory_order_acquire) > 0) {
        for (int spin = 0; spin < 4000; ++spin) {
            bbx_cpp_cpu_pause();
            if (g_bbx_cpp_pool.remaining.load(std::memory_order_acquire) == 0) break;
        }
    }
    if (g_bbx_cpp_pool.remaining.load(std::memory_order_acquire) > 0) {
        pthread_mutex_lock(&g_bbx_cpp_pool.done_mutex);
        while (g_bbx_cpp_pool.remaining.load(std::memory_order_acquire) > 0) {
            pthread_cond_wait(&g_bbx_cpp_pool.done_cond, &g_bbx_cpp_pool.done_mutex);
        }
        pthread_mutex_unlock(&g_bbx_cpp_pool.done_mutex);
    }

    std::exception_ptr exc = g_bbx_cpp_pool.first_exc;
    g_bbx_cpp_pool.first_exc = nullptr;
    pthread_mutex_unlock(&g_bbx_cpp_pool.dispatch_mutex);
    if (exc) std::rethrow_exception(exc);
}

template <typename Fn>
static void bbx_parallel_for_workers(int64_t n, int64_t num_workers, Fn&& fn) {
    if (n <= 0) return;
    auto trampoline = [](int64_t idx, int64_t tid, void* raw_ctx) {
        (*static_cast<Fn*>(raw_ctx))(idx, tid);
    };
    bbx_cpp_pool_dispatch(n, num_workers, false, trampoline, &fn);
}

template <typename Fn>
static void bbx_parallel_for_chunks(int64_t n, int64_t num_workers, int64_t min_grain, Fn&& fn) {
    if (n <= 0) return;
    const int64_t max_chunks = (min_grain > 0) ? ((n + min_grain - 1) / min_grain) : n;
    const int64_t n_threads = std::max<int64_t>(1, std::min<int64_t>(num_workers, max_chunks));
    if (n_threads <= 1 || g_bbx_in_cpp_pool_worker) {
        fn(0, n, 0);
        return;
    }
    const int64_t n_chunks = std::min<int64_t>(max_chunks, n_threads * 4);
    const int64_t chunk_sz = (n + n_chunks - 1) / n_chunks;
    auto body = [&](int64_t c, int64_t tid) {
        const int64_t a0 = c * chunk_sz;
        const int64_t a1 = std::min<int64_t>(n, a0 + chunk_sz);
        if (a0 < a1) fn(a0, a1, tid);
    };
    auto trampoline = [](int64_t idx, int64_t tid, void* raw_ctx) {
        (*static_cast<decltype(body)*>(raw_ctx))(idx, tid);
    };
    bbx_cpp_pool_dispatch(n_chunks, n_threads, true, trampoline, &body);
}
#else
static thread_local bool g_bbx_in_cpp_pool_worker = false;
template <typename Fn>
static void bbx_parallel_for_workers(int64_t n, int64_t num_workers, Fn&& fn) {
    if (n <= 0) return;
    const int64_t n_threads = std::max<int64_t>(1, std::min<int64_t>(num_workers, n));
    if (n_threads <= 1) {
        for (int64_t i = 0; i < n; ++i) fn(i, 0);
        return;
    }
    std::atomic<int64_t> next_idx{0};
    std::exception_ptr first_exc = nullptr;
    std::mutex exc_mu;
    auto worker = [&](int64_t tid) {
        try {
            while (true) {
                const int64_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (idx >= n) break;
                fn(idx, tid);
            }
        } catch (...) {
            std::lock_guard<std::mutex> lk(exc_mu);
            if (!first_exc) first_exc = std::current_exception();
        }
    };
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(n_threads - 1));
    struct ThreadJoinGuard {
        std::vector<std::thread>& ts;
        ~ThreadJoinGuard() {
            for (auto& th : ts) {
                if (th.joinable()) th.join();
            }
        }
    } join_guard{threads};
    for (int64_t t = 1; t < n_threads; ++t) threads.emplace_back(worker, t);
    worker(0);
    for (auto& th : threads) if (th.joinable()) th.join();
    if (first_exc) std::rethrow_exception(first_exc);
}

template <typename Fn>
static void bbx_parallel_for_chunks(int64_t n, int64_t num_workers, int64_t min_grain, Fn&& fn) {
    if (n <= 0) return;
    const int64_t max_chunks = (min_grain > 0) ? ((n + min_grain - 1) / min_grain) : n;
    const int64_t n_threads = std::max<int64_t>(1, std::min<int64_t>(num_workers, max_chunks));
    if (n_threads <= 1) {
        fn(0, n, 0);
        return;
    }
    const int64_t n_chunks = std::min<int64_t>(max_chunks, n_threads * 4);
    const int64_t chunk_sz = (n + n_chunks - 1) / n_chunks;
    bbx_parallel_for_workers(n_chunks, n_threads, [&](int64_t c, int64_t tid) {
        const int64_t a0 = c * chunk_sz;
        const int64_t a1 = std::min<int64_t>(n, a0 + chunk_sz);
        if (a0 < a1) fn(a0, a1, tid);
    });
}
#endif

struct SegBvhNode {
    double min_x, max_x, min_y, max_y;
    int32_t left;   // >= 0: left child; -1: leaf
    int32_t right;  // >= 0: right child; for leaf: start index in leaf arrays
    int32_t count;  // for leaf: segment count
};

static inline double seg_box_dist_sq_f64(double px, double py, const SegBvhNode& nd) {
    double dx = 0.0, dy = 0.0;
    if (px < nd.min_x) dx = nd.min_x - px;
    else if (px > nd.max_x) dx = px - nd.max_x;
    if (py < nd.min_y) dy = nd.min_y - py;
    else if (py > nd.max_y) dy = py - nd.max_y;
    return dx * dx + dy * dy;
}

static inline double seg_box_to_box_dist_sq_f64(
        double qmin_x, double qmax_x, double qmin_y, double qmax_y, const SegBvhNode& nd) {
    double dx = 0.0, dy = 0.0;
    if (qmax_x < nd.min_x) dx = nd.min_x - qmax_x;
    else if (qmin_x > nd.max_x) dx = qmin_x - nd.max_x;
    if (qmax_y < nd.min_y) dy = nd.min_y - qmax_y;
    else if (qmin_y > nd.max_y) dy = qmin_y - nd.max_y;
    return dx * dx + dy * dy;
}

static inline float bbx_sign_f32(float v) {
    if (std::isnan(v)) return v;
    return (v > 0.0f) ? 1.0f : ((v < 0.0f) ? -1.0f : 0.0f);
}

static inline float bbx_safe_inv_dot_f32(float dot) {
    if (dot == 0.0f) return 0.0f;
    const float inv = 1.0f / dot;
    // Subnormal dot overflows 1/dot to +Inf; store qNaN so unordered SIMD screen
    // forwards this segment to exact float32 division in seg_bvh_try_exact_update.
    return std::isfinite(inv) ? inv : std::numeric_limits<float>::quiet_NaN();
}

struct SegBvh {
    int64_t S = 0;
    int64_t handle = 0;
    double max_seg_len = 0.0;
    Hash128 hash = {0, 0};
    bool has_seg_hash = false;
    Hash128 poly_hash = {0, 0};
    bool has_poly_hash = false;
    std::vector<SegBvhNode> nodes;
    // Leaf-ordered segment arrays (+8 padded for safe 8-wide AVX2 loads)
    std::vector<float> o_sx, o_sy, o_ex, o_ey, o_invd;
    std::vector<int32_t> o_orig;
    // Original-index arrays for O(1) warm-seed & sign evaluation
    std::vector<float> st_x, st_y, ste_x, ste_y, invd;
    std::vector<int32_t> pidx, nidx;
    std::vector<uint8_t> pv, nv, cb, ca;
};

static std::mutex g_seg_bvh_mutex;
static std::vector<std::shared_ptr<const SegBvh>> g_seg_bvh_cache;
static int64_t g_seg_bvh_next_handle = 1;
static constexpr size_t kSegBvhCacheMax = 512;

static std::shared_ptr<const SegBvh> get_seg_bvh_by_handle(int64_t handle, int64_t S) {
    if (handle <= 0) return nullptr;
    std::lock_guard<std::mutex> lk(g_seg_bvh_mutex);
    for (const auto& entry : g_seg_bvh_cache) {
        if (entry->handle == handle && (S < 0 || entry->S == S)) {
            return entry;
        }
    }
    return nullptr;
}

static void finalize_seg_bvh_tree(SegBvh& bvh, int64_t num_workers = 1) {
    const int64_t S = bvh.S;
    const size_t Su = static_cast<size_t>(S);

    // Build per-segment AABBs and midpoints in double precision so
    // large UTM-scale coordinates (>= 4.2e6) cannot suffer float32 ULP shrinkage.
    std::vector<double> seg_min_x(Su), seg_max_x(Su);
    std::vector<double> seg_min_y(Su), seg_max_y(Su);
    std::vector<double> seg_mid_x(Su), seg_mid_y(Su);
    std::vector<int32_t> perm(Su);

    double max_seg_len = 0.0;
    for (int64_t s = 0; s < S; ++s) {
        const double ex = static_cast<double>(bvh.ste_x[s]);
        const double ey = static_cast<double>(bvh.ste_y[s]);
        if (std::isfinite(ex) && std::isfinite(ey)) {
            const double sl = std::hypot(ex, ey);
            if (sl > max_seg_len) max_seg_len = sl;
        }
    }
    bvh.max_seg_len = max_seg_len;

    const bool use_mt = (num_workers > 1 && S >= 8192 && !g_bbx_in_cpp_pool_worker);
    if (use_mt) {
        bbx_parallel_for_chunks(S, num_workers, 1024, [&](int64_t s0, int64_t s1, int64_t) {
            const double inf = std::numeric_limits<double>::infinity();
            for (int64_t s = s0; s < s1; ++s) {
                perm[static_cast<size_t>(s)] = static_cast<int32_t>(s);
                const double sx0 = static_cast<double>(bvh.st_x[s]);
                const double sy0 = static_cast<double>(bvh.st_y[s]);
                const double sx1 = sx0 + static_cast<double>(bvh.ste_x[s]);
                const double sy1 = sy0 + static_cast<double>(bvh.ste_y[s]);
                if (std::isfinite(sx0) && std::isfinite(sx1) && std::isfinite(sy0) && std::isfinite(sy1)) {
                    seg_min_x[s] = (sx0 < sx1) ? sx0 : sx1;
                    seg_max_x[s] = (sx0 > sx1) ? sx0 : sx1;
                    seg_min_y[s] = (sy0 < sy1) ? sy0 : sy1;
                    seg_max_y[s] = (sy0 > sy1) ? sy0 : sy1;
                    seg_mid_x[s] = 0.5 * (sx0 + sx1);
                    seg_mid_y[s] = 0.5 * (sy0 + sy1);
                } else {
                    seg_min_x[s] = -inf;
                    seg_max_x[s] = inf;
                    seg_min_y[s] = -inf;
                    seg_max_y[s] = inf;
                    seg_mid_x[s] = 0.0;
                    seg_mid_y[s] = 0.0;
                }
            }
        });
    } else {
        for (int64_t s = 0; s < S; ++s) {
            perm[static_cast<size_t>(s)] = static_cast<int32_t>(s);
            const double sx0 = static_cast<double>(bvh.st_x[s]);
            const double sy0 = static_cast<double>(bvh.st_y[s]);
            const double sx1 = sx0 + static_cast<double>(bvh.ste_x[s]);
            const double sy1 = sy0 + static_cast<double>(bvh.ste_y[s]);
            if (std::isfinite(sx0) && std::isfinite(sx1) && std::isfinite(sy0) && std::isfinite(sy1)) {
                seg_min_x[s] = (sx0 < sx1) ? sx0 : sx1;
                seg_max_x[s] = (sx0 > sx1) ? sx0 : sx1;
                seg_min_y[s] = (sy0 < sy1) ? sy0 : sy1;
                seg_max_y[s] = (sy0 > sy1) ? sy0 : sy1;
                seg_mid_x[s] = 0.5 * (sx0 + sx1);
                seg_mid_y[s] = 0.5 * (sy0 + sy1);
            } else {
                const double inf = std::numeric_limits<double>::infinity();
                seg_min_x[s] = -inf;
                seg_max_x[s] = inf;
                seg_min_y[s] = -inf;
                seg_max_y[s] = inf;
                seg_mid_x[s] = 0.0;
                seg_mid_y[s] = 0.0;
            }
        }
    }

    constexpr int64_t LEAF_MAX = 16;
    auto build_into = [&](std::vector<SegBvhNode>& out_nodes, int64_t lo0, int64_t hi0) -> int32_t {
        auto rec = [&](auto& self, int64_t lo, int64_t hi) -> int32_t {
            const int32_t nid = static_cast<int32_t>(out_nodes.size());
            out_nodes.emplace_back();
            double bmin_x = seg_min_x[perm[lo]], bmax_x = seg_max_x[perm[lo]];
            double bmin_y = seg_min_y[perm[lo]], bmax_y = seg_max_y[perm[lo]];
            double cmin_x = seg_mid_x[perm[lo]], cmax_x = cmin_x;
            double cmin_y = seg_mid_y[perm[lo]], cmax_y = cmin_y;
            for (int64_t i = lo + 1; i < hi; ++i) {
                const int32_t si = perm[i];
                if (seg_min_x[si] < bmin_x) bmin_x = seg_min_x[si];
                if (seg_max_x[si] > bmax_x) bmax_x = seg_max_x[si];
                if (seg_min_y[si] < bmin_y) bmin_y = seg_min_y[si];
                if (seg_max_y[si] > bmax_y) bmax_y = seg_max_y[si];
                if (seg_mid_x[si] < cmin_x) cmin_x = seg_mid_x[si];
                if (seg_mid_x[si] > cmax_x) cmax_x = seg_mid_x[si];
                if (seg_mid_y[si] < cmin_y) cmin_y = seg_mid_y[si];
                if (seg_mid_y[si] > cmax_y) cmax_y = seg_mid_y[si];
            }
            const double span_x = cmax_x - cmin_x;
            const double span_y = cmax_y - cmin_y;
            if (hi - lo <= LEAF_MAX || (!(span_x > 0.0) && !(span_y > 0.0))) {
                SegBvhNode& nd = out_nodes[nid];
                nd.min_x = bmin_x; nd.max_x = bmax_x; nd.min_y = bmin_y; nd.max_y = bmax_y;
                nd.left = -1;
                nd.right = static_cast<int32_t>(lo);
                nd.count = static_cast<int32_t>(hi - lo);
                return nid;
            }
            const int64_t mid = lo + (hi - lo) / 2;
            if (span_x >= span_y) {
                std::nth_element(perm.begin() + lo, perm.begin() + mid, perm.begin() + hi,
                    [&](int32_t a, int32_t b) { return bbx_nan_safe_lt_f64(seg_mid_x[a], seg_mid_x[b]); });
            } else {
                std::nth_element(perm.begin() + lo, perm.begin() + mid, perm.begin() + hi,
                    [&](int32_t a, int32_t b) { return bbx_nan_safe_lt_f64(seg_mid_y[a], seg_mid_y[b]); });
            }
            const int32_t lc = self(self, lo, mid);
            const int32_t rc = self(self, mid, hi);
            SegBvhNode& nd = out_nodes[nid];
            nd.min_x = bmin_x; nd.max_x = bmax_x; nd.min_y = bmin_y; nd.max_y = bmax_y;
            nd.left = lc;
            nd.right = rc;
            nd.count = 0;
            return nid;
        };
        return rec(rec, lo0, hi0);
    };

    if (use_mt) {
        // Level-by-level parallel top-down split into up to 64 independent subtrees,
        // then build every subtree concurrently in thread-local buffers and stitch offsets.
        struct FrontierTask {
            int32_t parent_nid;
            int8_t child_side; // 0 = left, 1 = right, -1 = root
            int64_t lo;
            int64_t hi;
        };
        bvh.nodes.clear();
        std::vector<FrontierTask> frontier = {{-1, -1, 0, S}};
        std::vector<FrontierTask> leaf_subtrees;
        const int max_top_depth = (num_workers >= 24) ? 6 : 5;
        for (int depth = 0; depth < max_top_depth && !frontier.empty(); ++depth) {
            const int64_t nf = static_cast<int64_t>(frontier.size());
            struct SplitRes {
                double bmin_x, bmax_x, bmin_y, bmax_y;
                int64_t mid;
                bool is_leaf;
            };
            std::vector<SplitRes> res(static_cast<size_t>(nf));
            bbx_parallel_for_workers(nf, std::min<int64_t>(num_workers, nf), [&](int64_t fi, int64_t) {
                const int64_t lo = frontier[static_cast<size_t>(fi)].lo;
                const int64_t hi = frontier[static_cast<size_t>(fi)].hi;
                double bmin_x = seg_min_x[perm[lo]], bmax_x = seg_max_x[perm[lo]];
                double bmin_y = seg_min_y[perm[lo]], bmax_y = seg_max_y[perm[lo]];
                double cmin_x = seg_mid_x[perm[lo]], cmax_x = cmin_x;
                double cmin_y = seg_mid_y[perm[lo]], cmax_y = cmin_y;
                for (int64_t i = lo + 1; i < hi; ++i) {
                    const int32_t si = perm[i];
                    if (seg_min_x[si] < bmin_x) bmin_x = seg_min_x[si];
                    if (seg_max_x[si] > bmax_x) bmax_x = seg_max_x[si];
                    if (seg_min_y[si] < bmin_y) bmin_y = seg_min_y[si];
                    if (seg_max_y[si] > bmax_y) bmax_y = seg_max_y[si];
                    if (seg_mid_x[si] < cmin_x) cmin_x = seg_mid_x[si];
                    if (seg_mid_x[si] > cmax_x) cmax_x = seg_mid_x[si];
                    if (seg_mid_y[si] < cmin_y) cmin_y = seg_mid_y[si];
                    if (seg_mid_y[si] > cmax_y) cmax_y = seg_mid_y[si];
                }
                const double span_x = cmax_x - cmin_x;
                const double span_y = cmax_y - cmin_y;
                if (hi - lo <= LEAF_MAX || (!(span_x > 0.0) && !(span_y > 0.0))) {
                    res[static_cast<size_t>(fi)] = {bmin_x, bmax_x, bmin_y, bmax_y, lo, true};
                    return;
                }
                const int64_t mid = lo + (hi - lo) / 2;
                if (span_x >= span_y) {
                    std::nth_element(perm.begin() + lo, perm.begin() + mid, perm.begin() + hi,
                        [&](int32_t a, int32_t b) { return bbx_nan_safe_lt_f64(seg_mid_x[a], seg_mid_x[b]); });
                } else {
                    std::nth_element(perm.begin() + lo, perm.begin() + mid, perm.begin() + hi,
                        [&](int32_t a, int32_t b) { return bbx_nan_safe_lt_f64(seg_mid_y[a], seg_mid_y[b]); });
                }
                res[static_cast<size_t>(fi)] = {bmin_x, bmax_x, bmin_y, bmax_y, mid, false};
            });
            std::vector<FrontierTask> next_frontier;
            next_frontier.reserve(static_cast<size_t>(nf * 2));
            for (int64_t fi = 0; fi < nf; ++fi) {
                const FrontierTask& ft = frontier[static_cast<size_t>(fi)];
                const SplitRes& sr = res[static_cast<size_t>(fi)];
                const int32_t nid = static_cast<int32_t>(bvh.nodes.size());
                SegBvhNode nd;
                nd.min_x = sr.bmin_x; nd.max_x = sr.bmax_x;
                nd.min_y = sr.bmin_y; nd.max_y = sr.bmax_y;
                if (sr.is_leaf) {
                    nd.left = -1;
                    nd.right = static_cast<int32_t>(ft.lo);
                    nd.count = static_cast<int32_t>(ft.hi - ft.lo);
                } else {
                    nd.left = -1;
                    nd.right = -1;
                    nd.count = 0;
                }
                bvh.nodes.push_back(nd);
                if (ft.parent_nid >= 0) {
                    if (ft.child_side == 0) bvh.nodes[ft.parent_nid].left = nid;
                    else bvh.nodes[ft.parent_nid].right = nid;
                }
                if (!sr.is_leaf) {
                    next_frontier.push_back({nid, 0, ft.lo, sr.mid});
                    next_frontier.push_back({nid, 1, sr.mid, ft.hi});
                }
            }
            frontier.swap(next_frontier);
        }
        leaf_subtrees.swap(frontier);
        const int64_t ns = static_cast<int64_t>(leaf_subtrees.size());
        if (ns > 0) {
            std::vector<std::vector<SegBvhNode>> sub_nodes(static_cast<size_t>(ns));
            bbx_parallel_for_workers(ns, std::min<int64_t>(num_workers, ns), [&](int64_t si, int64_t) {
                const FrontierTask& ft = leaf_subtrees[static_cast<size_t>(si)];
                sub_nodes[static_cast<size_t>(si)].reserve(static_cast<size_t>((ft.hi - ft.lo) / 4 + 8));
                build_into(sub_nodes[static_cast<size_t>(si)], ft.lo, ft.hi);
            });
            std::vector<int32_t> offsets(static_cast<size_t>(ns));
            int32_t total_nodes = static_cast<int32_t>(bvh.nodes.size());
            for (int64_t si = 0; si < ns; ++si) {
                offsets[static_cast<size_t>(si)] = total_nodes;
                const FrontierTask& ft = leaf_subtrees[static_cast<size_t>(si)];
                if (ft.parent_nid >= 0) {
                    if (ft.child_side == 0) bvh.nodes[ft.parent_nid].left = total_nodes;
                    else bvh.nodes[ft.parent_nid].right = total_nodes;
                }
                total_nodes += static_cast<int32_t>(sub_nodes[static_cast<size_t>(si)].size());
            }
            bvh.nodes.resize(static_cast<size_t>(total_nodes));
            bbx_parallel_for_workers(ns, std::min<int64_t>(num_workers, ns), [&](int64_t si, int64_t) {
                const int32_t off = offsets[static_cast<size_t>(si)];
                const auto& src = sub_nodes[static_cast<size_t>(si)];
                SegBvhNode* dst = bvh.nodes.data() + off;
                const size_t cnt = src.size();
                for (size_t j = 0; j < cnt; ++j) {
                    SegBvhNode nd = src[j];
                    if (nd.left >= 0) {
                        nd.left += off;
                        nd.right += off;
                    }
                    dst[j] = nd;
                }
            });
        }
    } else {
        bvh.nodes.reserve(Su / 4 + 16);
        build_into(bvh.nodes, 0, S);
    }

    const size_t Su_pad = Su + 16;
    bvh.o_sx.resize(Su_pad); bvh.o_sy.resize(Su_pad);
    bvh.o_ex.resize(Su_pad); bvh.o_ey.resize(Su_pad);
    bvh.o_invd.resize(Su_pad);
    bvh.o_orig.resize(Su_pad);
    if (use_mt) {
        bbx_parallel_for_chunks(S, num_workers, 1024, [&](int64_t i0, int64_t i1, int64_t) {
            for (int64_t i = i0; i < i1; ++i) {
                const int32_t si = perm[i];
                bvh.o_orig[i] = si;
                bvh.o_sx[i] = bvh.st_x[si];
                bvh.o_sy[i] = bvh.st_y[si];
                bvh.o_ex[i] = bvh.ste_x[si];
                bvh.o_ey[i] = bvh.ste_y[si];
                bvh.o_invd[i] = bvh.invd[si];
            }
        });
    } else {
        for (int64_t i = 0; i < S; ++i) {
            const int32_t si = perm[i];
            bvh.o_orig[i] = si;
            bvh.o_sx[i] = bvh.st_x[si];
            bvh.o_sy[i] = bvh.st_y[si];
            bvh.o_ex[i] = bvh.ste_x[si];
            bvh.o_ey[i] = bvh.ste_y[si];
            bvh.o_invd[i] = bvh.invd[si];
        }
    }
    for (size_t i = Su; i < Su_pad; ++i) {
        bvh.o_orig[i] = 0;
        bvh.o_sx[i] = 0.0f; bvh.o_sy[i] = 0.0f;
        bvh.o_ex[i] = 0.0f; bvh.o_ey[i] = 0.0f;
        bvh.o_invd[i] = 0.0f;
    }
}

static std::shared_ptr<const SegBvh> get_or_build_seg_bvh(
        const float* st_p,
        const float* ste_p,
        const float* dot_p,
        const int64_t* pidx_p,
        const int64_t* nidx_p,
        const bool* pv_p,
        const bool* nv_p,
        const bool* cb_p,
        const bool* ca_p,
        int64_t S) {
    Hash128 h = bbx_hash128_bytes(st_p, static_cast<size_t>(S) * 2 * sizeof(float));
    h = bbx_hash128_bytes(ste_p, static_cast<size_t>(S) * 2 * sizeof(float), h);
    h = bbx_hash128_bytes(dot_p, static_cast<size_t>(S) * sizeof(float), h);
    h = bbx_hash128_bytes(pidx_p, static_cast<size_t>(S) * sizeof(int64_t), h);
    h = bbx_hash128_bytes(nidx_p, static_cast<size_t>(S) * sizeof(int64_t), h);
    h = bbx_hash128_bytes(pv_p, static_cast<size_t>(S) * sizeof(bool), h);
    h = bbx_hash128_bytes(nv_p, static_cast<size_t>(S) * sizeof(bool), h);
    h = bbx_hash128_bytes(cb_p, static_cast<size_t>(S) * sizeof(bool), h);
    h = bbx_hash128_bytes(ca_p, static_cast<size_t>(S) * sizeof(bool), h);
    {
        std::lock_guard<std::mutex> lk(g_seg_bvh_mutex);
        for (const auto& entry : g_seg_bvh_cache) {
            if (entry->has_seg_hash && entry->S == S && entry->hash == h) {
                return entry;
            }
        }
    }

    // Validate prior/next indices once to guarantee safe indexing
    for (int64_t s = 0; s < S; ++s) {
        TORCH_CHECK(pidx_p[s] >= 0 && pidx_p[s] < S && nidx_p[s] >= 0 && nidx_p[s] < S,
                    "prior_idx / next_idx out of bounds [0, ", S, ")");
    }

    auto bvh = std::make_shared<SegBvh>();
    bvh->S = S;
    bvh->hash = h;
    bvh->has_seg_hash = true;
    const size_t Su = static_cast<size_t>(S);
    bvh->st_x.resize(Su); bvh->st_y.resize(Su);
    bvh->ste_x.resize(Su); bvh->ste_y.resize(Su);
    bvh->invd.resize(Su);
    bvh->pidx.resize(Su); bvh->nidx.resize(Su);
    bvh->pv.resize(Su); bvh->nv.resize(Su);
    bvh->cb.resize(Su); bvh->ca.resize(Su);

    for (int64_t s = 0; s < S; ++s) {
        bvh->st_x[s] = st_p[s * 2 + 0];
        bvh->st_y[s] = st_p[s * 2 + 1];
        bvh->ste_x[s] = ste_p[s * 2 + 0];
        bvh->ste_y[s] = ste_p[s * 2 + 1];
        bvh->invd[s] = bbx_safe_inv_dot_f32(dot_p[s]);
        bvh->pidx[s] = static_cast<int32_t>(pidx_p[s]);
        bvh->nidx[s] = static_cast<int32_t>(nidx_p[s]);
        bvh->pv[s] = pv_p[s] ? 1u : 0u;
        bvh->nv[s] = nv_p[s] ? 1u : 0u;
        bvh->cb[s] = cb_p[s] ? 1u : 0u;
        bvh->ca[s] = ca_p[s] ? 1u : 0u;
    }

    finalize_seg_bvh_tree(*bvh);

    {
        std::lock_guard<std::mutex> lk(g_seg_bvh_mutex);
        for (const auto& entry : g_seg_bvh_cache) {
            if (entry->has_seg_hash && entry->S == S && entry->hash == h) {
                return entry;
            }
        }
        bvh->handle = g_seg_bvh_next_handle++;
        if (g_seg_bvh_cache.size() >= kSegBvhCacheMax) {
            g_seg_bvh_cache.erase(g_seg_bvh_cache.begin());
        }
        g_seg_bvh_cache.push_back(bvh);
    }
    return bvh;
}

BBX_NO_FMA static std::shared_ptr<const SegBvh> get_or_build_seg_bvh_from_polylines(
        const float* px_p,
        const float* py_p,
        int64_t num_pts,
        const int64_t* len_p,
        int64_t num_polys,
        double cycle_tolerance) {
    if (num_polys <= 0) return nullptr;
    int64_t total_segs = 0;
    int64_t max_len = 0;
    int64_t total_pts = 0;
    for (int64_t p = 0; p < num_polys; ++p) {
        const int64_t L = len_p[p];
        TORCH_CHECK(L >= 0, "polyline_lengths must be non-negative, got ", L);
        TORCH_CHECK(L <= num_pts - total_pts,
                    "Sum of polyline_lengths exceeds polyline_x length (", num_pts, ")");
        total_pts += L;
        if (L > max_len) max_len = L;
        if (L >= 2) total_segs += (L - 1);
    }
    if (total_segs == 0) return nullptr;

    Hash128 ph = bbx_hash128_bytes(px_p, static_cast<size_t>(total_pts) * sizeof(float));
    ph = bbx_hash128_bytes(py_p, static_cast<size_t>(total_pts) * sizeof(float), ph);
    ph = bbx_hash128_bytes(len_p, static_cast<size_t>(num_polys) * sizeof(int64_t), ph);
    ph = bbx_hash128_bytes(&cycle_tolerance, sizeof(double), ph);
    {
        std::lock_guard<std::mutex> lk(g_seg_bvh_mutex);
        for (const auto& entry : g_seg_bvh_cache) {
            if (entry->has_poly_hash && entry->S == total_segs && entry->poly_hash == ph) {
                return entry;
            }
        }
    }

    auto bvh = std::make_shared<SegBvh>();
    bvh->S = total_segs;
    bvh->poly_hash = ph;
    bvh->has_poly_hash = true;
    const size_t Su = static_cast<size_t>(total_segs);
    bvh->st_x.resize(Su); bvh->st_y.resize(Su);
    bvh->ste_x.resize(Su); bvh->ste_y.resize(Su);
    bvh->invd.resize(Su);
    bvh->pidx.resize(Su); bvh->nidx.resize(Su);
    bvh->pv.resize(Su); bvh->nv.resize(Su);
    bvh->cb.resize(Su); bvh->ca.resize(Su);

    const float tol_f = static_cast<float>(cycle_tolerance);
    int64_t pt_off = 0;
    int64_t seg_off = 0;
    for (int64_t p = 0; p < num_polys; ++p) {
        const int64_t L = len_p[p];
        if (L < 2) {
            pt_off += L;
            continue;
        }
        const float dx_c = px_p[pt_off] - px_p[pt_off + L - 1];
        const float dy_c = py_p[pt_off] - py_p[pt_off + L - 1];
        const bool is_cyclic = (L == max_len) && (std::sqrt(dx_c * dx_c + dy_c * dy_c) < tol_f);
        const int64_t n_seg = L - 1;
        const int32_t first_seg = static_cast<int32_t>(seg_off);
        const int32_t last_seg = static_cast<int32_t>(seg_off + n_seg - 1);
        for (int64_t j = 0; j < n_seg; ++j) {
            const int64_t s = seg_off + j;
            const float sx = px_p[pt_off + j];
            const float sy = py_p[pt_off + j];
            const float ex = px_p[pt_off + j + 1] - sx;
            const float ey = py_p[pt_off + j + 1] - sy;
            const float dot = ex * ex + ey * ey;
            bvh->st_x[s] = sx;
            bvh->st_y[s] = sy;
            bvh->ste_x[s] = ex;
            bvh->ste_y[s] = ey;
            bvh->invd[s] = bbx_safe_inv_dot_f32(dot);
            const bool is_first = (j == 0);
            const bool is_last = (j == n_seg - 1);
            bvh->pidx[s] = is_first ? (is_cyclic ? last_seg : static_cast<int32_t>(s)) : static_cast<int32_t>(s - 1);
            bvh->nidx[s] = is_last ? (is_cyclic ? first_seg : static_cast<int32_t>(s)) : static_cast<int32_t>(s + 1);
            bvh->pv[s] = (!is_first || is_cyclic) ? 1u : 0u;
            bvh->nv[s] = (!is_last || is_cyclic) ? 1u : 0u;
        }
        pt_off += L;
        seg_off += n_seg;
    }

    for (int64_t s = 0; s < total_segs; ++s) {
        const int32_t pi = bvh->pidx[s];
        const int32_t ni = bvh->nidx[s];
        const float ex = bvh->ste_x[s];
        const float ey = bvh->ste_y[s];
        bvh->cb[s] = ((bvh->ste_x[pi] * ey - bvh->ste_y[pi] * ex) > 0.0f) ? 1u : 0u;
        bvh->ca[s] = ((ex * bvh->ste_y[ni] - ey * bvh->ste_x[ni]) > 0.0f) ? 1u : 0u;
    }

    finalize_seg_bvh_tree(*bvh);

    {
        std::lock_guard<std::mutex> lk(g_seg_bvh_mutex);
        for (const auto& entry : g_seg_bvh_cache) {
            if (entry->has_poly_hash && entry->S == total_segs && entry->poly_hash == ph) {
                return entry;
            }
        }
        bvh->handle = g_seg_bvh_next_handle++;
        if (g_seg_bvh_cache.size() >= kSegBvhCacheMax) {
            g_seg_bvh_cache.erase(g_seg_bvh_cache.begin());
        }
        g_seg_bvh_cache.push_back(bvh);
    }
    return bvh;
}

static inline float finalize_seg_bvh_corner_sd(
        float px, float py, float best_dist, float best_rt, int32_t best_k, const SegBvh& bvh) {
    const float spx_k = px - bvh.st_x[best_k];
    const float spy_k = py - bvh.st_y[best_k];
    const float n_k = bbx_sign_f32(spx_k * bvh.ste_y[best_k] - spy_k * bvh.ste_x[best_k]);

    float sign_k = n_k;
    if (best_rt < 0.0f && bvh.pv[best_k]) {
        const int32_t pi = bvh.pidx[best_k];
        const float n_p = bbx_sign_f32((px - bvh.st_x[pi]) * bvh.ste_y[pi]
                                     - (py - bvh.st_y[pi]) * bvh.ste_x[pi]);
        sign_k = bvh.cb[best_k] ? ((n_k > n_p) ? n_k : n_p) : ((n_k < n_p) ? n_k : n_p);
    } else if (best_rt > 1.0f && bvh.nv[best_k]) {
        const int32_t ni = bvh.nidx[best_k];
        const float n_n = bbx_sign_f32((px - bvh.st_x[ni]) * bvh.ste_y[ni]
                                     - (py - bvh.st_y[ni]) * bvh.ste_x[ni]);
        sign_k = bvh.ca[best_k] ? ((n_k > n_n) ? n_k : n_n) : ((n_k < n_n) ? n_k : n_n);
    }
    return sign_k * best_dist;
}

// Exact upstream IEEE-754 float32 distance/projection evaluation (dot_sp_se / dot and argmin(sqrt(d2)))
// called only on the rare winning / near-tied candidate segments that pass the fast invd SIMD screen.
BBX_NO_FMA static inline bool seg_bvh_try_exact_update(
        float px, float py, int32_t ok, const SegBvh& bvh,
        float& best_dist, float& best_d2_hi, float& best_rt, int32_t& best_k, double& thresh_d2) {
    const float spx = px - bvh.st_x[ok];
    const float spy = py - bvh.st_y[ok];
    const float ex = bvh.ste_x[ok];
    const float ey = bvh.ste_y[ok];
    const float dot = ex * ex + ey * ey;
    const float rt = (dot != 0.0f) ? ((spx * ex + spy * ey) / dot) : 0.0f;
    const float tc = (rt < 0.0f) ? 0.0f : ((rt > 1.0f) ? 1.0f : rt);
    const float dx = spx - ex * tc;
    const float dy = spy - ey * tc;
    const float d2 = dx * dx + dy * dy;
    const float dist = std::sqrt(d2);
    if (std::isfinite(dist) && (dist < best_dist || (dist == best_dist && ok < best_k))) {
        best_dist = dist;
        best_rt = rt;
        best_k = ok;
        const double bd = static_cast<double>(dist);
        const double bd2 = bd * bd;
        const double bd_pad = bd + 4e-7 * bvh.max_seg_len;
        const double hi = (bd_pad * bd_pad) * 1.001 + 1e-5;
        best_d2_hi = (hi < static_cast<double>(std::numeric_limits<float>::max()))
            ? static_cast<float>(hi) : std::numeric_limits<float>::infinity();
        thresh_d2 = bd2 + 1e-4 * (1.0 + bd2);
        return true;
    }
    return false;
}

#if BBX_HAVE_X86_SIMD
BBX_TARGET_AVX2 static float query_seg_bvh_point_avx2(
        float px, float py, const SegBvh& bvh, int32_t& warm_k) {
    if (!std::isfinite(px) || !std::isfinite(py)) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    const SegBvhNode* nd_p = bvh.nodes.data();
    const float* os_x = bvh.o_sx.data(); const float* os_y = bvh.o_sy.data();
    const float* oe_x = bvh.o_ex.data(); const float* oe_y = bvh.o_ey.data();
    const float* oi_d = bvh.o_invd.data();
    const int32_t* oo_p = bvh.o_orig.data();

    const double px_d = static_cast<double>(px);
    const double py_d = static_cast<double>(py);

    float best_dist = std::numeric_limits<float>::infinity();
    float best_d2_hi = std::numeric_limits<float>::infinity();
    float best_rt = 0.0f;
    int32_t best_k = 0;
    double thresh_d2 = std::numeric_limits<double>::infinity();

    if (warm_k >= 0 && warm_k < static_cast<int32_t>(bvh.S)) {
        seg_bvh_try_exact_update(px, py, warm_k, bvh, best_dist, best_d2_hi, best_rt, best_k, thresh_d2);
    }

    const __m256 vpx = _mm256_set1_ps(px);
    const __m256 vpy = _mm256_set1_ps(py);
    const __m256 v0 = _mm256_setzero_ps();
    const __m256 v1 = _mm256_set1_ps(1.0f);
    __m256 vbest = _mm256_set1_ps(best_d2_hi);

    struct StackItem { int32_t nid; double dist_sq; };
    StackItem stack[64];
    int sp = 0;
    stack[sp++] = {0, 0.0};
    while (sp > 0) {
        const StackItem cur = stack[--sp];
        if (cur.dist_sq > thresh_d2) continue;
        const SegBvhNode& nd = nd_p[cur.nid];
        if (nd.left < 0) {
            const int32_t start = nd.right;
            const int32_t end = start + nd.count;
            for (int32_t i = start; i < end; i += 8) {
                const int32_t rem = end - i;
                const int valid_mask = (rem >= 8) ? 0xFF : ((1 << rem) - 1);
                const __m256 spx = _mm256_sub_ps(vpx, _mm256_loadu_ps(os_x + i));
                const __m256 spy = _mm256_sub_ps(vpy, _mm256_loadu_ps(os_y + i));
                const __m256 ex = _mm256_loadu_ps(oe_x + i);
                const __m256 ey = _mm256_loadu_ps(oe_y + i);
                const __m256 rt = _mm256_mul_ps(
                    _mm256_add_ps(_mm256_mul_ps(spx, ex), _mm256_mul_ps(spy, ey)),
                    _mm256_loadu_ps(oi_d + i));
                const __m256 tc = _mm256_min_ps(v1, _mm256_max_ps(v0, rt));
                const __m256 dx = _mm256_sub_ps(spx, _mm256_mul_ps(ex, tc));
                const __m256 dy = _mm256_sub_ps(spy, _mm256_mul_ps(ey, tc));
                const __m256 d2 = _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy));
                int mask = _mm256_movemask_ps(_mm256_cmp_ps(d2, vbest, _CMP_NGT_UQ)) & valid_mask;
                if (mask != 0) {
                    while (mask != 0) {
                        const int lane = __builtin_ctz(static_cast<unsigned int>(mask));
                        mask &= mask - 1;
                        const int32_t ok = oo_p[i + lane];
                        if (seg_bvh_try_exact_update(px, py, ok, bvh, best_dist, best_d2_hi, best_rt, best_k, thresh_d2)) {
                            vbest = _mm256_set1_ps(best_d2_hi);
                        }
                    }
                }
            }
        } else {
            const double dl = seg_box_dist_sq_f64(px_d, py_d, nd_p[nd.left]);
            const double dr = seg_box_dist_sq_f64(px_d, py_d, nd_p[nd.right]);
            if (dl <= dr) {
                if (dr <= thresh_d2) stack[sp++] = {nd.right, dr};
                if (dl <= thresh_d2) stack[sp++] = {nd.left, dl};
            } else {
                if (dl <= thresh_d2) stack[sp++] = {nd.left, dl};
                if (dr <= thresh_d2) stack[sp++] = {nd.right, dr};
            }
        }
    }
    warm_k = best_k;
    return finalize_seg_bvh_corner_sd(px, py, best_dist, best_rt, best_k, bvh);
}

BBX_TARGET_AVX2 static void wosac_road_edge_boxes_avx2(
        int64_t b0, int64_t b1, int64_t T,
        const float* cx_p, const float* cy_p,
        const float* len_p, const float* wid_p,
        const float* h_p, const bool* v_p,
        bool len_per_step, bool wid_per_step,
        const SegBvh& bvh, float* out_p) {
    const SegBvhNode* nd_p = bvh.nodes.data();
    const float* os_x = bvh.o_sx.data(); const float* os_y = bvh.o_sy.data();
    const float* oe_x = bvh.o_ex.data(); const float* oe_y = bvh.o_ey.data();
    const float* oi_d = bvh.o_invd.data();
    const int32_t* oo_p = bvh.o_orig.data();
    const int32_t S32 = static_cast<int32_t>(bvh.S);
    const __m256 v0 = _mm256_setzero_ps();
    const __m256 v1 = _mm256_set1_ps(1.0f);

    struct StackItem { int32_t nid; double dist_sq; };
    StackItem stack[64];

    for (int64_t b = b0; b < b1; ++b) {
        const int64_t row_off = b * T;
        int32_t warm_k[4] = {-1, -1, -1, -1};
        const float l_const = len_per_step ? 0.0f : (len_p[b] * 0.5f);
        const float w_const = wid_per_step ? 0.0f : (wid_p[b] * 0.5f);
        bool has_prev = false;
        float prev_x = 0.0f, prev_y = 0.0f, prev_h = 0.0f, prev_l2 = 0.0f, prev_w2 = 0.0f, prev_out = 0.0f;
        for (int64_t t = 0; t < T; ++t) {
            const int64_t idx = row_off + t;
            if (!v_p[idx]) {
                out_p[idx] = -1e10f;
                continue;
            }
            const float x = cx_p[idx];
            const float y = cy_p[idx];
            const float h = h_p[idx];
            const float l2 = len_per_step ? (len_p[idx] * 0.5f) : l_const;
            const float w2 = wid_per_step ? (wid_p[idx] * 0.5f) : w_const;
            if (has_prev && x == prev_x && y == prev_y && h == prev_h && l2 == prev_l2 && w2 == prev_w2) {
                out_p[idx] = prev_out;
                continue;
            }
            const float cf = std::cos(h);
            const float sf = std::sin(h);
            const float lc = l2 * cf, ls = l2 * sf;
            const float wc = w2 * cf, ws = w2 * sf;

            const float px[4] = {(lc - ws) + x, (-lc - ws) + x, (-lc + ws) + x, (lc + ws) + x};
            const float py[4] = {(ls + wc) + y, (-ls + wc) + y, (-ls - wc) + y, (ls - wc) + y};
            if (!std::isfinite(px[0]) || !std::isfinite(py[0]) ||
                !std::isfinite(px[1]) || !std::isfinite(py[1]) ||
                !std::isfinite(px[2]) || !std::isfinite(py[2]) ||
                !std::isfinite(px[3]) || !std::isfinite(py[3])) {
                out_p[idx] = std::numeric_limits<float>::quiet_NaN();
                continue;
            }

            float best_dist[4] = {
                std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity(),
                std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()
            };
            float best_d2_hi[4] = {
                std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity(),
                std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()
            };
            float best_rt[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            int32_t best_k[4] = {0, 0, 0, 0};
            double thresh_d2[4] = {
                std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(),
                std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()
            };

            // Cross-seed all 4 corners from the unique previous-step winners
            int32_t uniq_wk[4];
            int n_wk = 0;
            for (int c = 0; c < 4; ++c) {
                const int32_t wk = warm_k[c];
                if (wk < 0 || wk >= S32) continue;
                bool dup = false;
                for (int u = 0; u < n_wk; ++u) {
                    if (uniq_wk[u] == wk) { dup = true; break; }
                }
                if (!dup) uniq_wk[n_wk++] = wk;
            }
            for (int u = 0; u < n_wk; ++u) {
                const int32_t wk = uniq_wk[u];
                for (int c = 0; c < 4; ++c) {
                    seg_bvh_try_exact_update(
                        px[c], py[c], wk, bvh, best_dist[c], best_d2_hi[c], best_rt[c], best_k[c], thresh_d2[c]);
                }
            }

            double max_thresh = thresh_d2[0];
            if (thresh_d2[1] > max_thresh) max_thresh = thresh_d2[1];
            if (thresh_d2[2] > max_thresh) max_thresh = thresh_d2[2];
            if (thresh_d2[3] > max_thresh) max_thresh = thresh_d2[3];

            const double px_d[4] = {
                static_cast<double>(px[0]), static_cast<double>(px[1]),
                static_cast<double>(px[2]), static_cast<double>(px[3])
            };
            const double py_d[4] = {
                static_cast<double>(py[0]), static_cast<double>(py[1]),
                static_cast<double>(py[2]), static_cast<double>(py[3])
            };
            double qmin_x = px_d[0], qmax_x = px_d[0], qmin_y = py_d[0], qmax_y = py_d[0];
            for (int c = 1; c < 4; ++c) {
                if (px_d[c] < qmin_x) qmin_x = px_d[c];
                if (px_d[c] > qmax_x) qmax_x = px_d[c];
                if (py_d[c] < qmin_y) qmin_y = py_d[c];
                if (py_d[c] > qmax_y) qmax_y = py_d[c];
            }

            const __m256 vpx[4] = {
                _mm256_set1_ps(px[0]), _mm256_set1_ps(px[1]),
                _mm256_set1_ps(px[2]), _mm256_set1_ps(px[3])
            };
            const __m256 vpy[4] = {
                _mm256_set1_ps(py[0]), _mm256_set1_ps(py[1]),
                _mm256_set1_ps(py[2]), _mm256_set1_ps(py[3])
            };
            __m256 vbest[4] = {
                _mm256_set1_ps(best_d2_hi[0]), _mm256_set1_ps(best_d2_hi[1]),
                _mm256_set1_ps(best_d2_hi[2]), _mm256_set1_ps(best_d2_hi[3])
            };

            int sp = 0;
            stack[sp++] = {0, 0.0};
            while (sp > 0) {
                const StackItem cur = stack[--sp];
                if (cur.dist_sq > max_thresh) continue;
                const SegBvhNode& nd = nd_p[cur.nid];
                if (nd.left < 0) {
                    int active_mask = 0;
                    for (int c = 0; c < 4; ++c) {
                        if (seg_box_dist_sq_f64(px_d[c], py_d[c], nd) <= thresh_d2[c]) {
                            active_mask |= (1 << c);
                        }
                    }
                    if (active_mask == 0) continue;

                    const int32_t start = nd.right;
                    const int32_t end = start + nd.count;
                    bool changed = false;
                    for (int32_t i = start; i < end; i += 8) {
                        const int32_t rem = end - i;
                        const int valid_mask = (rem >= 8) ? 0xFF : ((1 << rem) - 1);
                        const __m256 vsx = _mm256_loadu_ps(os_x + i);
                        const __m256 vsy = _mm256_loadu_ps(os_y + i);
                        const __m256 vex = _mm256_loadu_ps(oe_x + i);
                        const __m256 vey = _mm256_loadu_ps(oe_y + i);
                        const __m256 vinv = _mm256_loadu_ps(oi_d + i);
                        int am = active_mask;
                        while (am != 0) {
                            const int c = __builtin_ctz(static_cast<unsigned int>(am));
                            am &= am - 1;
                            const __m256 spx = _mm256_sub_ps(vpx[c], vsx);
                            const __m256 spy = _mm256_sub_ps(vpy[c], vsy);
                            const __m256 rt = _mm256_mul_ps(
                                _mm256_add_ps(_mm256_mul_ps(spx, vex), _mm256_mul_ps(spy, vey)), vinv);
                            const __m256 tc = _mm256_min_ps(v1, _mm256_max_ps(v0, rt));
                            const __m256 dx = _mm256_sub_ps(spx, _mm256_mul_ps(vex, tc));
                            const __m256 dy = _mm256_sub_ps(spy, _mm256_mul_ps(vey, tc));
                            const __m256 d2 = _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy));
                            int mask = _mm256_movemask_ps(_mm256_cmp_ps(d2, vbest[c], _CMP_NGT_UQ)) & valid_mask;
                            if (mask != 0) {
                                while (mask != 0) {
                                    const int lane = __builtin_ctz(static_cast<unsigned int>(mask));
                                    mask &= mask - 1;
                                    const int32_t ok = oo_p[i + lane];
                                    if (seg_bvh_try_exact_update(
                                            px[c], py[c], ok, bvh,
                                            best_dist[c], best_d2_hi[c], best_rt[c], best_k[c], thresh_d2[c])) {
                                        vbest[c] = _mm256_set1_ps(best_d2_hi[c]);
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                    if (changed) {
                        max_thresh = thresh_d2[0];
                        if (thresh_d2[1] > max_thresh) max_thresh = thresh_d2[1];
                        if (thresh_d2[2] > max_thresh) max_thresh = thresh_d2[2];
                        if (thresh_d2[3] > max_thresh) max_thresh = thresh_d2[3];
                    }
                } else {
                    const double dl = seg_box_to_box_dist_sq_f64(qmin_x, qmax_x, qmin_y, qmax_y, nd_p[nd.left]);
                    const double dr = seg_box_to_box_dist_sq_f64(qmin_x, qmax_x, qmin_y, qmax_y, nd_p[nd.right]);
                    if (dl <= dr) {
                        if (dr <= max_thresh) stack[sp++] = {nd.right, dr};
                        if (dl <= max_thresh) stack[sp++] = {nd.left, dl};
                    } else {
                        if (dl <= max_thresh) stack[sp++] = {nd.left, dl};
                        if (dr <= max_thresh) stack[sp++] = {nd.right, dr};
                    }
                }
            }

            float d[4];
            for (int c = 0; c < 4; ++c) {
                warm_k[c] = best_k[c];
                d[c] = finalize_seg_bvh_corner_sd(px[c], py[c], best_dist[c], best_rt[c], best_k[c], bvh);
            }
            float res_v;
            if (std::isnan(d[0]) || std::isnan(d[1]) || std::isnan(d[2]) || std::isnan(d[3])) {
                res_v = std::numeric_limits<float>::quiet_NaN();
            } else {
                const float m01 = (d[0] >= d[1]) ? d[0] : d[1];
                const float m23 = (d[2] >= d[3]) ? d[2] : d[3];
                res_v = (m01 >= m23) ? m01 : m23;
            }
            out_p[idx] = res_v;
            has_prev = true;
            prev_x = x; prev_y = y; prev_h = h; prev_l2 = l2; prev_w2 = w2; prev_out = res_v;
        }
    }
}
#endif

BBX_NO_FMA static inline float query_seg_bvh_point(
        float px, float py, const SegBvh& bvh, int32_t& warm_k) {
    if (!std::isfinite(px) || !std::isfinite(py)) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    const SegBvhNode* nd_p = bvh.nodes.data();
    const float* os_x = bvh.o_sx.data(); const float* os_y = bvh.o_sy.data();
    const float* oe_x = bvh.o_ex.data(); const float* oe_y = bvh.o_ey.data();
    const float* oi_d = bvh.o_invd.data();
    const int32_t* oo_p = bvh.o_orig.data();

    const double px_d = static_cast<double>(px);
    const double py_d = static_cast<double>(py);

    float best_dist = std::numeric_limits<float>::infinity();
    float best_d2_hi = std::numeric_limits<float>::infinity();
    float best_rt = 0.0f;
    int32_t best_k = 0;
    double thresh_d2 = std::numeric_limits<double>::infinity();

    // Warm-seed upper bound from spatially/temporally coherent previous winning segment
    if (warm_k >= 0 && warm_k < static_cast<int32_t>(bvh.S)) {
        seg_bvh_try_exact_update(px, py, warm_k, bvh, best_dist, best_d2_hi, best_rt, best_k, thresh_d2);
    }

    struct StackItem { int32_t nid; double dist_sq; };
    StackItem stack[64];
    int sp = 0;
    stack[sp++] = {0, 0.0};
    while (sp > 0) {
        const StackItem cur = stack[--sp];
        if (cur.dist_sq > thresh_d2) {
            continue;
        }
        const SegBvhNode& nd = nd_p[cur.nid];
        if (nd.left < 0) {
            const int32_t start = nd.right;
            const int32_t end = start + nd.count;
            int32_t i = start;
#if BBX_HAVE_X86_SIMD
            const __m128 vpx = _mm_set1_ps(px);
            const __m128 vpy = _mm_set1_ps(py);
            const __m128 v0 = _mm_setzero_ps();
            const __m128 v1 = _mm_set1_ps(1.0f);
            __m128 vbest = _mm_set1_ps(best_d2_hi);
            for (; i + 4 <= end; i += 4) {
                const __m128 spx = _mm_sub_ps(vpx, _mm_loadu_ps(os_x + i));
                const __m128 spy = _mm_sub_ps(vpy, _mm_loadu_ps(os_y + i));
                const __m128 ex = _mm_loadu_ps(oe_x + i);
                const __m128 ey = _mm_loadu_ps(oe_y + i);
                const __m128 rt = _mm_mul_ps(_mm_add_ps(_mm_mul_ps(spx, ex), _mm_mul_ps(spy, ey)), _mm_loadu_ps(oi_d + i));
                const __m128 tc = _mm_min_ps(v1, _mm_max_ps(v0, rt));
                const __m128 dx = _mm_sub_ps(spx, _mm_mul_ps(ex, tc));
                const __m128 dy = _mm_sub_ps(spy, _mm_mul_ps(ey, tc));
                const __m128 d2 = _mm_add_ps(_mm_mul_ps(dx, dx), _mm_mul_ps(dy, dy));
                int mask = _mm_movemask_ps(_mm_cmpngt_ps(d2, vbest));
                if (mask != 0) {
                    while (mask != 0) {
                        const int lane = __builtin_ctz(static_cast<unsigned int>(mask));
                        mask &= mask - 1;
                        const int32_t ok = oo_p[i + lane];
                        if (seg_bvh_try_exact_update(px, py, ok, bvh, best_dist, best_d2_hi, best_rt, best_k, thresh_d2)) {
                            vbest = _mm_set1_ps(best_d2_hi);
                        }
                    }
                }
            }
#endif
            for (; i < end; ++i) {
                const float spx = px - os_x[i];
                const float spy = py - os_y[i];
                const float ex = oe_x[i];
                const float ey = oe_y[i];
                const float rt = (spx * ex + spy * ey) * oi_d[i];
                const float tc = (rt < 0.0f) ? 0.0f : ((rt > 1.0f) ? 1.0f : rt);
                const float dx = spx - ex * tc;
                const float dy = spy - ey * tc;
                const float d2 = dx * dx + dy * dy;
                if (!(d2 > best_d2_hi)) {
                    seg_bvh_try_exact_update(px, py, oo_p[i], bvh, best_dist, best_d2_hi, best_rt, best_k, thresh_d2);
                }
            }
        } else {
            const double dl = seg_box_dist_sq_f64(px_d, py_d, nd_p[nd.left]);
            const double dr = seg_box_dist_sq_f64(px_d, py_d, nd_p[nd.right]);
            if (dl <= dr) {
                if (dr <= thresh_d2) stack[sp++] = {nd.right, dr};
                if (dl <= thresh_d2) stack[sp++] = {nd.left, dl};
            } else {
                if (dl <= thresh_d2) stack[sp++] = {nd.left, dl};
                if (dr <= thresh_d2) stack[sp++] = {nd.right, dr};
            }
        }
    }

    warm_k = best_k;
    return finalize_seg_bvh_corner_sd(px, py, best_dist, best_rt, best_k, bvh);
}

BBX_NO_FMA static void wosac_road_edge_boxes_scalar(
        int64_t b0, int64_t b1, int64_t T,
        const float* cx_p, const float* cy_p,
        const float* len_p, const float* wid_p,
        const float* h_p, const bool* v_p,
        bool len_per_step, bool wid_per_step,
        const SegBvh& bvh, float* out_p) {
    const SegBvhNode* nd_p = bvh.nodes.data();
    const float* os_x = bvh.o_sx.data(); const float* os_y = bvh.o_sy.data();
    const float* oe_x = bvh.o_ex.data(); const float* oe_y = bvh.o_ey.data();
    const float* oi_d = bvh.o_invd.data();
    const int32_t* oo_p = bvh.o_orig.data();
    const int32_t S32 = static_cast<int32_t>(bvh.S);

    struct StackItem { int32_t nid; double dist_sq; };
    StackItem stack[64];

    for (int64_t b = b0; b < b1; ++b) {
        const int64_t row_off = b * T;
        int32_t warm_k[4] = {-1, -1, -1, -1};
        const float l_const = len_per_step ? 0.0f : (len_p[b] * 0.5f);
        const float w_const = wid_per_step ? 0.0f : (wid_p[b] * 0.5f);
        bool has_prev = false;
        float prev_x = 0.0f, prev_y = 0.0f, prev_h = 0.0f, prev_l2 = 0.0f, prev_w2 = 0.0f, prev_out = 0.0f;
        for (int64_t t = 0; t < T; ++t) {
            const int64_t idx = row_off + t;
            if (!v_p[idx]) {
                out_p[idx] = -1e10f;
                continue;
            }
            const float x = cx_p[idx];
            const float y = cy_p[idx];
            const float h = h_p[idx];
            const float l2 = len_per_step ? (len_p[idx] * 0.5f) : l_const;
            const float w2 = wid_per_step ? (wid_p[idx] * 0.5f) : w_const;
            if (has_prev && x == prev_x && y == prev_y && h == prev_h && l2 == prev_l2 && w2 == prev_w2) {
                out_p[idx] = prev_out;
                continue;
            }
            const float cf = std::cos(h);
            const float sf = std::sin(h);
            const float lc = l2 * cf, ls = l2 * sf;
            const float wc = w2 * cf, ws = w2 * sf;

            const float px[4] = {(lc - ws) + x, (-lc - ws) + x, (-lc + ws) + x, (lc + ws) + x};
            const float py[4] = {(ls + wc) + y, (-ls + wc) + y, (-ls - wc) + y, (ls - wc) + y};
            if (!std::isfinite(px[0]) || !std::isfinite(py[0]) ||
                !std::isfinite(px[1]) || !std::isfinite(py[1]) ||
                !std::isfinite(px[2]) || !std::isfinite(py[2]) ||
                !std::isfinite(px[3]) || !std::isfinite(py[3])) {
                out_p[idx] = std::numeric_limits<float>::quiet_NaN();
                continue;
            }

            float best_dist[4] = {
                std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity(),
                std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()
            };
            float best_d2_hi[4] = {
                std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity(),
                std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()
            };
            float best_rt[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            int32_t best_k[4] = {0, 0, 0, 0};
            double thresh_d2[4] = {
                std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(),
                std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()
            };

            int32_t uniq_wk[4];
            int n_wk = 0;
            for (int c = 0; c < 4; ++c) {
                const int32_t wk = warm_k[c];
                if (wk < 0 || wk >= S32) continue;
                bool dup = false;
                for (int u = 0; u < n_wk; ++u) {
                    if (uniq_wk[u] == wk) { dup = true; break; }
                }
                if (!dup) uniq_wk[n_wk++] = wk;
            }
            for (int u = 0; u < n_wk; ++u) {
                const int32_t wk = uniq_wk[u];
                for (int c = 0; c < 4; ++c) {
                    seg_bvh_try_exact_update(
                        px[c], py[c], wk, bvh, best_dist[c], best_d2_hi[c], best_rt[c], best_k[c], thresh_d2[c]);
                }
            }

            double max_thresh = thresh_d2[0];
            if (thresh_d2[1] > max_thresh) max_thresh = thresh_d2[1];
            if (thresh_d2[2] > max_thresh) max_thresh = thresh_d2[2];
            if (thresh_d2[3] > max_thresh) max_thresh = thresh_d2[3];

            const double px_d[4] = {
                static_cast<double>(px[0]), static_cast<double>(px[1]),
                static_cast<double>(px[2]), static_cast<double>(px[3])
            };
            const double py_d[4] = {
                static_cast<double>(py[0]), static_cast<double>(py[1]),
                static_cast<double>(py[2]), static_cast<double>(py[3])
            };
            double qmin_x = px_d[0], qmax_x = px_d[0], qmin_y = py_d[0], qmax_y = py_d[0];
            for (int c = 1; c < 4; ++c) {
                if (px_d[c] < qmin_x) qmin_x = px_d[c];
                if (px_d[c] > qmax_x) qmax_x = px_d[c];
                if (py_d[c] < qmin_y) qmin_y = py_d[c];
                if (py_d[c] > qmax_y) qmax_y = py_d[c];
            }

            int sp = 0;
            stack[sp++] = {0, 0.0};
            while (sp > 0) {
                const StackItem cur = stack[--sp];
                if (cur.dist_sq > max_thresh) continue;
                const SegBvhNode& nd = nd_p[cur.nid];
                if (nd.left < 0) {
                    int active_mask = 0;
                    for (int c = 0; c < 4; ++c) {
                        if (seg_box_dist_sq_f64(px_d[c], py_d[c], nd) <= thresh_d2[c]) {
                            active_mask |= (1 << c);
                        }
                    }
                    if (active_mask == 0) continue;

                    const int32_t start = nd.right;
                    const int32_t end = start + nd.count;
                    bool changed = false;
                    for (int32_t i = start; i < end; ++i) {
                        const float sx = os_x[i], sy = os_y[i];
                        const float ex = oe_x[i], ey = oe_y[i];
                        const float invd = oi_d[i];
                        const int32_t ok = oo_p[i];
                        for (int c = 0; c < 4; ++c) {
                            if (!(active_mask & (1 << c))) continue;
                            const float spx = px[c] - sx;
                            const float spy = py[c] - sy;
                            const float rt = (spx * ex + spy * ey) * invd;
                            const float tc = (rt < 0.0f) ? 0.0f : ((rt > 1.0f) ? 1.0f : rt);
                            const float dx = spx - ex * tc;
                            const float dy = spy - ey * tc;
                            const float d2 = dx * dx + dy * dy;
                            if (!(d2 > best_d2_hi[c])) {
                                if (seg_bvh_try_exact_update(
                                        px[c], py[c], ok, bvh,
                                        best_dist[c], best_d2_hi[c], best_rt[c], best_k[c], thresh_d2[c])) {
                                    changed = true;
                                }
                            }
                        }
                    }
                    if (changed) {
                        max_thresh = thresh_d2[0];
                        if (thresh_d2[1] > max_thresh) max_thresh = thresh_d2[1];
                        if (thresh_d2[2] > max_thresh) max_thresh = thresh_d2[2];
                        if (thresh_d2[3] > max_thresh) max_thresh = thresh_d2[3];
                    }
                } else {
                    const double dl = seg_box_to_box_dist_sq_f64(qmin_x, qmax_x, qmin_y, qmax_y, nd_p[nd.left]);
                    const double dr = seg_box_to_box_dist_sq_f64(qmin_x, qmax_x, qmin_y, qmax_y, nd_p[nd.right]);
                    if (dl <= dr) {
                        if (dr <= max_thresh) stack[sp++] = {nd.right, dr};
                        if (dl <= max_thresh) stack[sp++] = {nd.left, dl};
                    } else {
                        if (dl <= max_thresh) stack[sp++] = {nd.left, dl};
                        if (dr <= max_thresh) stack[sp++] = {nd.right, dr};
                    }
                }
            }

            float d[4];
            for (int c = 0; c < 4; ++c) {
                warm_k[c] = best_k[c];
                d[c] = finalize_seg_bvh_corner_sd(px[c], py[c], best_dist[c], best_rt[c], best_k[c], bvh);
            }
            float res_v;
            if (std::isnan(d[0]) || std::isnan(d[1]) || std::isnan(d[2]) || std::isnan(d[3])) {
                res_v = std::numeric_limits<float>::quiet_NaN();
            } else {
                const float m01 = (d[0] >= d[1]) ? d[0] : d[1];
                const float m23 = (d[2] >= d[3]) ? d[2] : d[3];
                res_v = (m01 >= m23) ? m01 : m23;
            }
            out_p[idx] = res_v;
            has_prev = true;
            prev_x = x; prev_y = y; prev_h = h; prev_l2 = l2; prev_w2 = w2; prev_out = res_v;
        }
    }
}

int64_t prepare_road_edge_bvh_cpu(
        torch::Tensor xy_starts,
        torch::Tensor start_to_end,
        torch::Tensor dot_se_se,
        torch::Tensor prior_idx,
        torch::Tensor next_idx,
        torch::Tensor is_prior_valid,
        torch::Tensor is_next_valid,
        torch::Tensor is_convex_before,
        torch::Tensor is_convex_after) {
    TORCH_CHECK(xy_starts.device().is_cpu() && start_to_end.device().is_cpu() &&
                dot_se_se.device().is_cpu() && prior_idx.device().is_cpu() &&
                next_idx.device().is_cpu() && is_prior_valid.device().is_cpu() &&
                is_next_valid.device().is_cpu() && is_convex_before.device().is_cpu() &&
                is_convex_after.device().is_cpu(),
                "prepare_road_edge_bvh_cpu expects CPU tensors");
    auto xys_s = xy_starts.contiguous();
    auto ste_c = start_to_end.contiguous();
    auto dot_c = dot_se_se.contiguous();
    auto p_idx_c = prior_idx.contiguous();
    auto n_idx_c = next_idx.contiguous();
    auto pv_c = is_prior_valid.contiguous();
    auto nv_c = is_next_valid.contiguous();
    auto cb_c = is_convex_before.contiguous();
    auto ca_c = is_convex_after.contiguous();

    TORCH_CHECK(xys_s.scalar_type() == torch::kFloat32 && ste_c.scalar_type() == torch::kFloat32 &&
                dot_c.scalar_type() == torch::kFloat32,
                "xy_starts, start_to_end, dot_se_se must be float32");
    TORCH_CHECK(p_idx_c.scalar_type() == torch::kInt64 && n_idx_c.scalar_type() == torch::kInt64,
                "prior_idx and next_idx must be int64");
    TORCH_CHECK(pv_c.scalar_type() == torch::kBool && nv_c.scalar_type() == torch::kBool &&
                cb_c.scalar_type() == torch::kBool && ca_c.scalar_type() == torch::kBool,
                "validity and convexity masks must be bool");
    TORCH_CHECK(xys_s.dim() == 2 && xys_s.size(1) == 2, "xy_starts must have shape (S, 2)");
    const int64_t S = xys_s.size(0);
    TORCH_CHECK(ste_c.dim() == 2 && ste_c.size(0) == S && ste_c.size(1) == 2,
                "start_to_end must have shape (S, 2)");
    TORCH_CHECK(dot_c.dim() == 1 && dot_c.size(0) == S, "dot_se_se must have shape (S,)");
    TORCH_CHECK(p_idx_c.dim() == 1 && p_idx_c.size(0) == S &&
                n_idx_c.dim() == 1 && n_idx_c.size(0) == S,
                "prior_idx and next_idx must have shape (S,)");
    TORCH_CHECK(pv_c.dim() == 1 && pv_c.size(0) == S &&
                nv_c.dim() == 1 && nv_c.size(0) == S &&
                cb_c.dim() == 1 && cb_c.size(0) == S &&
                ca_c.dim() == 1 && ca_c.size(0) == S,
                "segment masks must have shape (S,)");
    if (S == 0) return -1;
    auto bvh = get_or_build_seg_bvh(
        xys_s.data_ptr<float>(), ste_c.data_ptr<float>(), dot_c.data_ptr<float>(),
        p_idx_c.data_ptr<int64_t>(), n_idx_c.data_ptr<int64_t>(),
        pv_c.data_ptr<bool>(), nv_c.data_ptr<bool>(),
        cb_c.data_ptr<bool>(), ca_c.data_ptr<bool>(), S);
    return bvh->handle;
}

int64_t prepare_road_edge_bvh_from_polylines_cpu(
        torch::Tensor polyline_x,
        torch::Tensor polyline_y,
        torch::Tensor polyline_lengths,
        double cycle_tolerance) {
    TORCH_CHECK(polyline_x.device().is_cpu() && polyline_y.device().is_cpu() &&
                polyline_lengths.device().is_cpu(),
                "prepare_road_edge_bvh_from_polylines_cpu expects CPU tensors");
    auto px_c = polyline_x.contiguous();
    auto py_c = polyline_y.contiguous();
    auto len_c = polyline_lengths.to(torch::kInt64).contiguous();
    TORCH_CHECK(px_c.scalar_type() == torch::kFloat32 && py_c.scalar_type() == torch::kFloat32,
                "polyline_x and polyline_y must be float32");
    TORCH_CHECK(px_c.dim() == 1 && py_c.dim() == 1 && px_c.size(0) == py_c.size(0),
                "polyline_x and polyline_y must be 1D tensors of equal length");
    TORCH_CHECK(len_c.dim() == 1, "polyline_lengths must be 1D");
    auto bvh = get_or_build_seg_bvh_from_polylines(
        px_c.data_ptr<float>(), py_c.data_ptr<float>(), px_c.size(0),
        len_c.data_ptr<int64_t>(), len_c.size(0), cycle_tolerance);
    return bvh ? bvh->handle : -1;
}

BBX_NO_FMA torch::Tensor signed_distance_to_segments_cpu(
        torch::Tensor xys,
        torch::Tensor xy_starts,
        torch::Tensor start_to_end,
        torch::Tensor dot_se_se,
        torch::Tensor prior_idx,
        torch::Tensor next_idx,
        torch::Tensor is_prior_valid,
        torch::Tensor is_next_valid,
        torch::Tensor is_convex_before,
        torch::Tensor is_convex_after) {
    TORCH_CHECK(xys.device().is_cpu() && xy_starts.device().is_cpu() &&
                start_to_end.device().is_cpu() && dot_se_se.device().is_cpu() &&
                prior_idx.device().is_cpu() && next_idx.device().is_cpu() &&
                is_prior_valid.device().is_cpu() && is_next_valid.device().is_cpu() &&
                is_convex_before.device().is_cpu() && is_convex_after.device().is_cpu(),
                "signed_distance_to_segments_cpu expects CPU tensors");
    auto xys_c = xys.contiguous();
    auto xys_s = xy_starts.contiguous();
    auto ste_c = start_to_end.contiguous();
    auto dot_c = dot_se_se.contiguous();
    auto p_idx_c = prior_idx.contiguous();
    auto n_idx_c = next_idx.contiguous();
    auto pv_c = is_prior_valid.contiguous();
    auto nv_c = is_next_valid.contiguous();
    auto cb_c = is_convex_before.contiguous();
    auto ca_c = is_convex_after.contiguous();

    TORCH_CHECK(xys_c.scalar_type() == torch::kFloat32 && xys_s.scalar_type() == torch::kFloat32 &&
                ste_c.scalar_type() == torch::kFloat32 && dot_c.scalar_type() == torch::kFloat32,
                "xys, xy_starts, start_to_end, dot_se_se must be float32");
    TORCH_CHECK(p_idx_c.scalar_type() == torch::kInt64 && n_idx_c.scalar_type() == torch::kInt64,
                "prior_idx and next_idx must be int64");
    TORCH_CHECK(pv_c.scalar_type() == torch::kBool && nv_c.scalar_type() == torch::kBool &&
                cb_c.scalar_type() == torch::kBool && ca_c.scalar_type() == torch::kBool,
                "validity and convexity masks must be bool");

    TORCH_CHECK(xys_c.dim() == 2 && xys_c.size(1) == 2, "xys must have shape (P, 2)");
    TORCH_CHECK(xys_s.dim() == 2 && xys_s.size(1) == 2, "xy_starts must have shape (S, 2)");
    const int64_t P = xys_c.size(0);
    const int64_t S = xys_s.size(0);
    TORCH_CHECK(ste_c.dim() == 2 && ste_c.size(0) == S && ste_c.size(1) == 2,
                "start_to_end must have shape (S, 2)");
    TORCH_CHECK(dot_c.dim() == 1 && dot_c.size(0) == S, "dot_se_se must have shape (S,)");
    TORCH_CHECK(p_idx_c.dim() == 1 && p_idx_c.size(0) == S &&
                n_idx_c.dim() == 1 && n_idx_c.size(0) == S,
                "prior_idx and next_idx must have shape (S,)");
    TORCH_CHECK(pv_c.dim() == 1 && pv_c.size(0) == S &&
                nv_c.dim() == 1 && nv_c.size(0) == S &&
                cb_c.dim() == 1 && cb_c.size(0) == S &&
                ca_c.dim() == 1 && ca_c.size(0) == S,
                "segment masks must have shape (S,)");

    auto out = torch::empty({P}, torch::TensorOptions().dtype(torch::kFloat32));
    if (P == 0) return out;
    if (S == 0) {
        out.fill_(1e10f);
        return out;
    }

    auto bvh = get_or_build_seg_bvh(
        xys_s.data_ptr<float>(), ste_c.data_ptr<float>(), dot_c.data_ptr<float>(),
        p_idx_c.data_ptr<int64_t>(), n_idx_c.data_ptr<int64_t>(),
        pv_c.data_ptr<bool>(), nv_c.data_ptr<bool>(),
        cb_c.data_ptr<bool>(), ca_c.data_ptr<bool>(), S);

    const float* pt_p = xys_c.data_ptr<float>();
    float* out_p = out.data_ptr<float>();
    const SegBvh& tree = *bvh;
    const bool use_avx2 = bbx_cpu_has_avx2();

    at::parallel_for(0, P, 256, [&](int64_t begin, int64_t end) {
        int32_t warm_k = -1;
#if BBX_HAVE_X86_SIMD
        if (use_avx2) {
            for (int64_t p = begin; p < end; ++p) {
                out_p[p] = query_seg_bvh_point_avx2(pt_p[p * 2 + 0], pt_p[p * 2 + 1], tree, warm_k);
            }
            return;
        }
#else
        (void)use_avx2;
#endif
        for (int64_t p = begin; p < end; ++p) {
            out_p[p] = query_seg_bvh_point(pt_p[p * 2 + 0], pt_p[p * 2 + 1], tree, warm_k);
        }
    });
    return out;
}

static torch::Tensor run_wosac_road_edge_boxes(
        const torch::Tensor& cx_c,
        const torch::Tensor& cy_c,
        const torch::Tensor& len_c,
        const torch::Tensor& wid_c,
        const torch::Tensor& h_c,
        const torch::Tensor& v_c,
        const SegBvh& tree) {
    TORCH_CHECK(cy_c.sizes() == cx_c.sizes() &&
                h_c.sizes() == cx_c.sizes() &&
                v_c.sizes() == cx_c.sizes(),
                "center_y, heading, and valid must match center_x shape");
    auto out = torch::empty_like(cx_c);
    const int64_t total = cx_c.numel();
    const int64_t T = (cx_c.dim() >= 1) ? cx_c.size(cx_c.dim() - 1) : 1;
    const int64_t B = (T > 0) ? (total / T) : 0;
    const bool len_per_step = (len_c.numel() == total);
    const bool wid_per_step = (wid_c.numel() == total);
    TORCH_CHECK(len_per_step || len_c.numel() == B,
                "length numel must match center_x or center_x/T");
    TORCH_CHECK(wid_per_step || wid_c.numel() == B,
                "width numel must match center_x or center_x/T");

    const float* cx_p = cx_c.data_ptr<float>();
    const float* cy_p = cy_c.data_ptr<float>();
    const float* len_p = len_c.data_ptr<float>();
    const float* wid_p = wid_c.data_ptr<float>();
    const float* h_p = h_c.data_ptr<float>();
    const bool* v_p = v_c.data_ptr<bool>();
    float* out_p = out.data_ptr<float>();
    const bool use_avx2 = bbx_cpu_has_avx2();

    at::parallel_for(0, B, 1, [&](int64_t b0, int64_t b1) {
#if BBX_HAVE_X86_SIMD
        if (use_avx2) {
            wosac_road_edge_boxes_avx2(
                b0, b1, T, cx_p, cy_p, len_p, wid_p, h_p, v_p,
                len_per_step, wid_per_step, tree, out_p);
            return;
        }
#else
        (void)use_avx2;
#endif
        wosac_road_edge_boxes_scalar(
            b0, b1, T, cx_p, cy_p, len_p, wid_p, h_p, v_p,
            len_per_step, wid_per_step, tree, out_p);
    });
    return out;
}

BBX_NO_FMA torch::Tensor wosac_distance_to_road_edge_cpu(
        torch::Tensor center_x,
        torch::Tensor center_y,
        torch::Tensor length,
        torch::Tensor width,
        torch::Tensor heading,
        torch::Tensor valid,
        torch::Tensor xy_starts,
        torch::Tensor start_to_end,
        torch::Tensor dot_se_se,
        torch::Tensor prior_idx,
        torch::Tensor next_idx,
        torch::Tensor is_prior_valid,
        torch::Tensor is_next_valid,
        torch::Tensor is_convex_before,
        torch::Tensor is_convex_after,
        int64_t bvh_handle) {
    TORCH_CHECK(center_x.device().is_cpu() && center_y.device().is_cpu() &&
                length.device().is_cpu() && width.device().is_cpu() &&
                heading.device().is_cpu() && valid.device().is_cpu() &&
                xy_starts.device().is_cpu() && start_to_end.device().is_cpu() &&
                dot_se_se.device().is_cpu() && prior_idx.device().is_cpu() &&
                next_idx.device().is_cpu() && is_prior_valid.device().is_cpu() &&
                is_next_valid.device().is_cpu() && is_convex_before.device().is_cpu() &&
                is_convex_after.device().is_cpu(),
                "wosac_distance_to_road_edge_cpu expects CPU tensors");
    TORCH_CHECK(center_x.scalar_type() == torch::kFloat32 && center_y.scalar_type() == torch::kFloat32 &&
                length.scalar_type() == torch::kFloat32 && width.scalar_type() == torch::kFloat32 &&
                heading.scalar_type() == torch::kFloat32,
                "wosac_distance_to_road_edge_cpu expects float32 box tensors");
    TORCH_CHECK(center_y.sizes() == center_x.sizes() &&
                heading.sizes() == center_x.sizes() &&
                valid.sizes() == center_x.sizes(),
                "wosac_distance_to_road_edge_cpu expects center_y, heading, and valid to match center_x shape");
    auto cx_c = center_x.contiguous();
    auto cy_c = center_y.contiguous();
    auto h_c = heading.contiguous();
    auto v_c = valid.to(torch::kBool).contiguous();
    const int64_t total = cx_c.numel();
    if (total == 0) return torch::empty_like(cx_c);
    TORCH_CHECK(xy_starts.dim() == 2 && xy_starts.size(1) == 2, "xy_starts must have shape (S, 2)");
    const int64_t S = xy_starts.size(0);
    if (S == 0) {
        auto out = torch::empty_like(cx_c);
        const bool* vp = v_c.data_ptr<bool>();
        float* op = out.data_ptr<float>();
        for (int64_t i = 0; i < total; ++i) op[i] = vp[i] ? 1e10f : -1e10f;
        return out;
    }

    auto bvh = get_seg_bvh_by_handle(bvh_handle, S);
    if (!bvh) {
        auto xys_s = xy_starts.contiguous();
        auto ste_c = start_to_end.contiguous();
        auto dot_c = dot_se_se.contiguous();
        auto p_idx_c = prior_idx.contiguous();
        auto n_idx_c = next_idx.contiguous();
        auto pv_c = is_prior_valid.contiguous();
        auto nv_c = is_next_valid.contiguous();
        auto cb_c = is_convex_before.contiguous();
        auto ca_c = is_convex_after.contiguous();
        TORCH_CHECK(xys_s.scalar_type() == torch::kFloat32 && ste_c.scalar_type() == torch::kFloat32 &&
                    dot_c.scalar_type() == torch::kFloat32,
                    "xy_starts, start_to_end, dot_se_se must be float32");
        TORCH_CHECK(p_idx_c.scalar_type() == torch::kInt64 && n_idx_c.scalar_type() == torch::kInt64,
                    "prior_idx and next_idx must be int64");
        TORCH_CHECK(pv_c.scalar_type() == torch::kBool && nv_c.scalar_type() == torch::kBool &&
                    cb_c.scalar_type() == torch::kBool && ca_c.scalar_type() == torch::kBool,
                    "validity and convexity masks must be bool");
        TORCH_CHECK(ste_c.dim() == 2 && ste_c.size(0) == S && ste_c.size(1) == 2 &&
                    dot_c.dim() == 1 && dot_c.size(0) == S &&
                    p_idx_c.dim() == 1 && p_idx_c.size(0) == S &&
                    n_idx_c.dim() == 1 && n_idx_c.size(0) == S &&
                    pv_c.dim() == 1 && pv_c.size(0) == S &&
                    nv_c.dim() == 1 && nv_c.size(0) == S &&
                    cb_c.dim() == 1 && cb_c.size(0) == S &&
                    ca_c.dim() == 1 && ca_c.size(0) == S,
                    "segment tensors shape mismatch");
        bvh = get_or_build_seg_bvh(
            xys_s.data_ptr<float>(), ste_c.data_ptr<float>(), dot_c.data_ptr<float>(),
            p_idx_c.data_ptr<int64_t>(), n_idx_c.data_ptr<int64_t>(),
            pv_c.data_ptr<bool>(), nv_c.data_ptr<bool>(),
            cb_c.data_ptr<bool>(), ca_c.data_ptr<bool>(), S);
    }

    auto len_c = length.contiguous();
    auto wid_c = width.contiguous();
    return run_wosac_road_edge_boxes(cx_c, cy_c, len_c, wid_c, h_c, v_c, *bvh);
}

BBX_NO_FMA torch::Tensor wosac_distance_to_road_edge_bvh_cpu(
        torch::Tensor center_x,
        torch::Tensor center_y,
        torch::Tensor length,
        torch::Tensor width,
        torch::Tensor heading,
        torch::Tensor valid,
        torch::Tensor polyline_x,
        torch::Tensor polyline_y,
        torch::Tensor polyline_lengths,
        double cycle_tolerance,
        int64_t bvh_handle) {
    TORCH_CHECK(center_x.device().is_cpu() && center_y.device().is_cpu() &&
                length.device().is_cpu() && width.device().is_cpu() &&
                heading.device().is_cpu() && valid.device().is_cpu() &&
                polyline_x.device().is_cpu() && polyline_y.device().is_cpu() &&
                polyline_lengths.device().is_cpu(),
                "wosac_distance_to_road_edge_bvh_cpu expects CPU tensors");
    TORCH_CHECK(center_x.scalar_type() == torch::kFloat32 && center_y.scalar_type() == torch::kFloat32 &&
                length.scalar_type() == torch::kFloat32 && width.scalar_type() == torch::kFloat32 &&
                heading.scalar_type() == torch::kFloat32,
                "wosac_distance_to_road_edge_bvh_cpu expects float32 box tensors");
    TORCH_CHECK(center_y.sizes() == center_x.sizes() &&
                heading.sizes() == center_x.sizes() &&
                valid.sizes() == center_x.sizes(),
                "wosac_distance_to_road_edge_bvh_cpu expects center_y, heading, and valid to match center_x shape");
    auto cx_c = center_x.contiguous();
    auto cy_c = center_y.contiguous();
    auto h_c = heading.contiguous();
    auto v_c = valid.to(torch::kBool).contiguous();
    const int64_t total = cx_c.numel();
    if (total == 0) return torch::empty_like(cx_c);

    auto bvh = get_seg_bvh_by_handle(bvh_handle, -1);
    if (!bvh) {
        auto px_c = polyline_x.contiguous();
        auto py_c = polyline_y.contiguous();
        auto pl_c = polyline_lengths.to(torch::kInt64).contiguous();
        TORCH_CHECK(px_c.scalar_type() == torch::kFloat32 && py_c.scalar_type() == torch::kFloat32,
                    "polyline_x and polyline_y must be float32");
        TORCH_CHECK(px_c.dim() == 1 && py_c.dim() == 1 && px_c.size(0) == py_c.size(0),
                    "polyline_x and polyline_y must be 1D tensors of equal length");
        TORCH_CHECK(pl_c.dim() == 1, "polyline_lengths must be 1D");
        bvh = get_or_build_seg_bvh_from_polylines(
            px_c.data_ptr<float>(), py_c.data_ptr<float>(), px_c.size(0),
            pl_c.data_ptr<int64_t>(), pl_c.size(0), cycle_tolerance);
        if (!bvh) {
            auto out = torch::empty_like(cx_c);
            const bool* vp = v_c.data_ptr<bool>();
            float* op = out.data_ptr<float>();
            for (int64_t i = 0; i < total; ++i) op[i] = vp[i] ? 1e10f : -1e10f;
            return out;
        }
    }

    auto len_c = length.contiguous();
    auto wid_c = width.contiguous();
    return run_wosac_road_edge_boxes(cx_c, cy_c, len_c, wid_c, h_c, v_c, *bvh);
}

BBX_NO_FMA static bool build_seg_bvh_from_polylines_indexed(
        const float* px_p,
        const float* py_p,
        int64_t num_pts,
        const int64_t* len_p,
        const int64_t* pt_off_p,
        const int64_t* poly_order_p,
        int64_t pl0,
        int64_t pl1,
        double cycle_tolerance,
        SegBvh& bvh,
        int64_t num_workers = 1) {
    if (pl1 <= pl0) return false;
    const int64_t n_pl = pl1 - pl0;
    int64_t total_segs = 0;
    int64_t max_len = 0;
    std::vector<int64_t> poly_seg_offs;
    const bool use_mt = (num_workers > 1 && n_pl >= 256 && !g_bbx_in_cpp_pool_worker);
    if (use_mt) poly_seg_offs.resize(static_cast<size_t>(n_pl));
    for (int64_t k = 0; k < n_pl; ++k) {
        if (use_mt) poly_seg_offs[static_cast<size_t>(k)] = total_segs;
        const int64_t p = poly_order_p[pl0 + k];
        const int64_t L = len_p[p];
        if (L < 2) continue;
        const int64_t pt_off = pt_off_p[p];
        if (pt_off < 0 || pt_off + L > num_pts) continue;
        if (L > max_len) max_len = L;
        total_segs += (L - 1);
    }
    if (total_segs == 0) return false;

    bvh.nodes.clear();
    const size_t Su = static_cast<size_t>(total_segs);
    bvh.st_x.resize(Su); bvh.st_y.resize(Su);
    bvh.ste_x.resize(Su); bvh.ste_y.resize(Su);
    bvh.invd.resize(Su);
    bvh.pidx.resize(Su); bvh.nidx.resize(Su);
    bvh.pv.resize(Su); bvh.nv.resize(Su);
    bvh.cb.resize(Su); bvh.ca.resize(Su);

    const float tol_f = static_cast<float>(cycle_tolerance);
    if (use_mt && total_segs >= 8192) {
        bbx_parallel_for_chunks(n_pl, num_workers, 64, [&](int64_t k0, int64_t k1, int64_t) {
            for (int64_t k = k0; k < k1; ++k) {
                const int64_t p = poly_order_p[pl0 + k];
                const int64_t L = len_p[p];
                if (L < 2) continue;
                const int64_t pt_off = pt_off_p[p];
                if (pt_off < 0 || pt_off + L > num_pts) continue;
                const int64_t seg_off = poly_seg_offs[static_cast<size_t>(k)];
                const float dx_c = px_p[pt_off] - px_p[pt_off + L - 1];
                const float dy_c = py_p[pt_off] - py_p[pt_off + L - 1];
                const bool is_cyclic = (L == max_len) && (std::sqrt(dx_c * dx_c + dy_c * dy_c) < tol_f);
                const int64_t n_seg = L - 1;
                const int32_t first_seg = static_cast<int32_t>(seg_off);
                const int32_t last_seg = static_cast<int32_t>(seg_off + n_seg - 1);
                for (int64_t j = 0; j < n_seg; ++j) {
                    const int64_t s = seg_off + j;
                    const float sx = px_p[pt_off + j];
                    const float sy = py_p[pt_off + j];
                    const float ex = px_p[pt_off + j + 1] - sx;
                    const float ey = py_p[pt_off + j + 1] - sy;
                    const float dot = ex * ex + ey * ey;
                    bvh.st_x[s] = sx;
                    bvh.st_y[s] = sy;
                    bvh.ste_x[s] = ex;
                    bvh.ste_y[s] = ey;
                    bvh.invd[s] = bbx_safe_inv_dot_f32(dot);
                    const bool is_first = (j == 0);
                    const bool is_last = (j == n_seg - 1);
                    bvh.pidx[s] = is_first ? (is_cyclic ? last_seg : static_cast<int32_t>(s)) : static_cast<int32_t>(s - 1);
                    bvh.nidx[s] = is_last ? (is_cyclic ? first_seg : static_cast<int32_t>(s)) : static_cast<int32_t>(s + 1);
                    bvh.pv[s] = (!is_first || is_cyclic) ? 1u : 0u;
                    bvh.nv[s] = (!is_last || is_cyclic) ? 1u : 0u;
                }
            }
        });
        bvh.S = total_segs;
        bbx_parallel_for_chunks(total_segs, num_workers, 1024, [&](int64_t s0, int64_t s1, int64_t) {
            for (int64_t s = s0; s < s1; ++s) {
                const int32_t pi = bvh.pidx[s];
                const int32_t ni = bvh.nidx[s];
                const float ex = bvh.ste_x[s];
                const float ey = bvh.ste_y[s];
                bvh.cb[s] = ((bvh.ste_x[pi] * ey - bvh.ste_y[pi] * ex) > 0.0f) ? 1u : 0u;
                bvh.ca[s] = ((ex * bvh.ste_y[ni] - ey * bvh.ste_x[ni]) > 0.0f) ? 1u : 0u;
            }
        });
        finalize_seg_bvh_tree(bvh, num_workers);
        return true;
    }

    int64_t seg_off = 0;
    for (int64_t pi = pl0; pi < pl1; ++pi) {
        const int64_t p = poly_order_p[pi];
        const int64_t L = len_p[p];
        if (L < 2) continue;
        const int64_t pt_off = pt_off_p[p];
        if (pt_off < 0 || pt_off + L > num_pts) continue;
        const float dx_c = px_p[pt_off] - px_p[pt_off + L - 1];
        const float dy_c = py_p[pt_off] - py_p[pt_off + L - 1];
        const bool is_cyclic = (L == max_len) && (std::sqrt(dx_c * dx_c + dy_c * dy_c) < tol_f);
        const int64_t n_seg = L - 1;
        const int32_t first_seg = static_cast<int32_t>(seg_off);
        const int32_t last_seg = static_cast<int32_t>(seg_off + n_seg - 1);
        for (int64_t j = 0; j < n_seg; ++j) {
            const int64_t s = seg_off + j;
            const float sx = px_p[pt_off + j];
            const float sy = py_p[pt_off + j];
            const float ex = px_p[pt_off + j + 1] - sx;
            const float ey = py_p[pt_off + j + 1] - sy;
            const float dot = ex * ex + ey * ey;
            bvh.st_x[s] = sx;
            bvh.st_y[s] = sy;
            bvh.ste_x[s] = ex;
            bvh.ste_y[s] = ey;
            bvh.invd[s] = bbx_safe_inv_dot_f32(dot);
            const bool is_first = (j == 0);
            const bool is_last = (j == n_seg - 1);
            bvh.pidx[s] = is_first ? (is_cyclic ? last_seg : static_cast<int32_t>(s)) : static_cast<int32_t>(s - 1);
            bvh.nidx[s] = is_last ? (is_cyclic ? first_seg : static_cast<int32_t>(s)) : static_cast<int32_t>(s + 1);
            bvh.pv[s] = (!is_first || is_cyclic) ? 1u : 0u;
            bvh.nv[s] = (!is_last || is_cyclic) ? 1u : 0u;
        }
        seg_off += n_seg;
    }

    if (seg_off == 0) {
        bvh.S = 0;
        return false;
    }
    bvh.S = seg_off;
    if (seg_off < total_segs) {
        const size_t actual_su = static_cast<size_t>(seg_off);
        bvh.st_x.resize(actual_su); bvh.st_y.resize(actual_su);
        bvh.ste_x.resize(actual_su); bvh.ste_y.resize(actual_su);
        bvh.invd.resize(actual_su);
        bvh.pidx.resize(actual_su); bvh.nidx.resize(actual_su);
        bvh.pv.resize(actual_su); bvh.nv.resize(actual_su);
        bvh.cb.resize(actual_su); bvh.ca.resize(actual_su);
    }

    for (int64_t s = 0; s < seg_off; ++s) {
        const int32_t pi = bvh.pidx[s];
        const int32_t ni = bvh.nidx[s];
        const float ex = bvh.ste_x[s];
        const float ey = bvh.ste_y[s];
        bvh.cb[s] = ((bvh.ste_x[pi] * ey - bvh.ste_y[pi] * ex) > 0.0f) ? 1u : 0u;
        bvh.ca[s] = ((ex * bvh.ste_y[ni] - ey * bvh.ste_x[ni]) > 0.0f) ? 1u : 0u;
    }

    finalize_seg_bvh_tree(bvh, num_workers);
    return true;
}

#if BBX_HAVE_X86_SIMD
BBX_TARGET_AVX512 static bool wosac_road_edge_one_row_avx512(
        int64_t T,
        const float* __restrict__ cx_row,
        const float* __restrict__ cy_row,
        const float* __restrict__ h_row,
        float l2,
        float w2,
        const bool* __restrict__ v_row,
        const bool* __restrict__ ref_valid_row,
        float offroad_thresh,
        const SegBvh& bvh,
        float* __restrict__ out_row,
        int32_t* __restrict__ seed_t0_k = nullptr) {
    const SegBvhNode* nd_p = bvh.nodes.data();
    const float* os_x = bvh.o_sx.data(); const float* os_y = bvh.o_sy.data();
    const float* oe_x = bvh.o_ex.data(); const float* oe_y = bvh.o_ey.data();
    const float* oi_d = bvh.o_invd.data();
    const int32_t* oo_p = bvh.o_orig.data();
    const int32_t S32 = static_cast<int32_t>(bvh.S);
    const __m512 v0 = _mm512_setzero_ps();
    const __m512 v1 = _mm512_set1_ps(1.0f);

    struct StackItem { int32_t nid; double dist_sq; };
    StackItem stack[64];

    int32_t warm_k[4] = {
        seed_t0_k ? seed_t0_k[0] : -1,
        seed_t0_k ? seed_t0_k[1] : -1,
        seed_t0_k ? seed_t0_k[2] : -1,
        seed_t0_k ? seed_t0_k[3] : -1
    };
    bool saved_t0 = false;
    bool has_prev = false;
    float prev_x = 0.0f, prev_y = 0.0f, prev_h = 0.0f, prev_out = 0.0f;
    bool any_offroad = false;

    for (int64_t t = 0; t < T; ++t) {
        if (v_row != nullptr && !v_row[t]) {
            out_row[t] = -1e10f;
            continue;
        }
        const float x = cx_row[t];
        const float y = cy_row[t];
        const float h = h_row[t];
        if (has_prev && x == prev_x && y == prev_y && h == prev_h) {
            out_row[t] = prev_out;
            if (ref_valid_row[t] && prev_out > offroad_thresh) any_offroad = true;
            continue;
        }
        const float cf = std::cos(h);
        const float sf = std::sin(h);
        const float lc = l2 * cf, ls = l2 * sf;
        const float wc = w2 * cf, ws = w2 * sf;

        const float px[4] = {(lc - ws) + x, (-lc - ws) + x, (-lc + ws) + x, (lc + ws) + x};
        const float py[4] = {(ls + wc) + y, (-ls + wc) + y, (-ls - wc) + y, (ls - wc) + y};
        if (!std::isfinite(px[0]) || !std::isfinite(py[0]) ||
            !std::isfinite(px[1]) || !std::isfinite(py[1]) ||
            !std::isfinite(px[2]) || !std::isfinite(py[2]) ||
            !std::isfinite(px[3]) || !std::isfinite(py[3])) {
            out_row[t] = std::numeric_limits<float>::quiet_NaN();
            continue;
        }

        float best_dist[4] = {
            std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()
        };
        float best_d2_hi[4] = {
            std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()
        };
        float best_rt[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int32_t best_k[4] = {0, 0, 0, 0};
        double thresh_d2[4] = {
            std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(),
            std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()
        };

        int32_t uniq_wk[4];
        int n_wk = 0;
        for (int c = 0; c < 4; ++c) {
            const int32_t wk = warm_k[c];
            if (wk < 0 || wk >= S32) continue;
            bool dup = false;
            for (int u = 0; u < n_wk; ++u) {
                if (uniq_wk[u] == wk) { dup = true; break; }
            }
            if (!dup) uniq_wk[n_wk++] = wk;
        }
        for (int u = 0; u < n_wk; ++u) {
            const int32_t wk = uniq_wk[u];
            for (int c = 0; c < 4; ++c) {
                seg_bvh_try_exact_update(
                    px[c], py[c], wk, bvh, best_dist[c], best_d2_hi[c], best_rt[c], best_k[c], thresh_d2[c]);
            }
        }

        double max_thresh = thresh_d2[0];
        if (thresh_d2[1] > max_thresh) max_thresh = thresh_d2[1];
        if (thresh_d2[2] > max_thresh) max_thresh = thresh_d2[2];
        if (thresh_d2[3] > max_thresh) max_thresh = thresh_d2[3];

        const double px_d[4] = {
            static_cast<double>(px[0]), static_cast<double>(px[1]),
            static_cast<double>(px[2]), static_cast<double>(px[3])
        };
        const double py_d[4] = {
            static_cast<double>(py[0]), static_cast<double>(py[1]),
            static_cast<double>(py[2]), static_cast<double>(py[3])
        };
        double qmin_x = px_d[0], qmax_x = px_d[0], qmin_y = py_d[0], qmax_y = py_d[0];
        for (int c = 1; c < 4; ++c) {
            if (px_d[c] < qmin_x) qmin_x = px_d[c];
            if (px_d[c] > qmax_x) qmax_x = px_d[c];
            if (py_d[c] < qmin_y) qmin_y = py_d[c];
            if (py_d[c] > qmax_y) qmax_y = py_d[c];
        }

        const __m512 vpx[4] = {
            _mm512_set1_ps(px[0]), _mm512_set1_ps(px[1]),
            _mm512_set1_ps(px[2]), _mm512_set1_ps(px[3])
        };
        const __m512 vpy[4] = {
            _mm512_set1_ps(py[0]), _mm512_set1_ps(py[1]),
            _mm512_set1_ps(py[2]), _mm512_set1_ps(py[3])
        };
        __m512 vbest[4] = {
            _mm512_set1_ps(best_d2_hi[0]), _mm512_set1_ps(best_d2_hi[1]),
            _mm512_set1_ps(best_d2_hi[2]), _mm512_set1_ps(best_d2_hi[3])
        };

        int sp = 0;
        stack[sp++] = {0, 0.0};
        while (sp > 0) {
            const StackItem cur = stack[--sp];
            if (cur.dist_sq > max_thresh) continue;
            const SegBvhNode& nd = nd_p[cur.nid];
            if (nd.left < 0) {
                int active_mask = 0;
                for (int c = 0; c < 4; ++c) {
                    if (seg_box_dist_sq_f64(px_d[c], py_d[c], nd) <= thresh_d2[c]) {
                        active_mask |= (1 << c);
                    }
                }
                if (active_mask == 0) continue;

                const int32_t start = nd.right;
                const int32_t end = start + nd.count;
                bool changed = false;
                for (int32_t i = start; i < end; i += 16) {
                    const int32_t rem = end - i;
                    const uint32_t valid_mask = (rem >= 16) ? 0xFFFFu : ((1u << rem) - 1u);
                    const __m512 vsx = _mm512_loadu_ps(os_x + i);
                    const __m512 vsy = _mm512_loadu_ps(os_y + i);
                    const __m512 vex = _mm512_loadu_ps(oe_x + i);
                    const __m512 vey = _mm512_loadu_ps(oe_y + i);
                    const __m512 vinv = _mm512_loadu_ps(oi_d + i);
                    int am = active_mask;
                    while (am != 0) {
                        const int c = __builtin_ctz(static_cast<unsigned int>(am));
                        am &= am - 1;
                        const __m512 spx = _mm512_sub_ps(vpx[c], vsx);
                        const __m512 spy = _mm512_sub_ps(vpy[c], vsy);
                        const __m512 rt = _mm512_mul_ps(
                            _mm512_add_ps(_mm512_mul_ps(spx, vex), _mm512_mul_ps(spy, vey)), vinv);
                        const __m512 tc = _mm512_min_ps(v1, _mm512_max_ps(v0, rt));
                        const __m512 dx = _mm512_sub_ps(spx, _mm512_mul_ps(vex, tc));
                        const __m512 dy = _mm512_sub_ps(spy, _mm512_mul_ps(vey, tc));
                        const __m512 d2 = _mm512_add_ps(_mm512_mul_ps(dx, dx), _mm512_mul_ps(dy, dy));
                        uint32_t mask = static_cast<uint32_t>(_mm512_cmp_ps_mask(d2, vbest[c], _CMP_NGT_UQ)) & valid_mask;
                        if (mask != 0) {
                            while (mask != 0) {
                                const int lane = __builtin_ctz(mask);
                                mask &= mask - 1u;
                                const int32_t ok = oo_p[i + lane];
                                if (seg_bvh_try_exact_update(
                                        px[c], py[c], ok, bvh,
                                        best_dist[c], best_d2_hi[c], best_rt[c], best_k[c], thresh_d2[c])) {
                                    vbest[c] = _mm512_set1_ps(best_d2_hi[c]);
                                    changed = true;
                                }
                            }
                        }
                    }
                }
                if (changed) {
                    max_thresh = thresh_d2[0];
                    if (thresh_d2[1] > max_thresh) max_thresh = thresh_d2[1];
                    if (thresh_d2[2] > max_thresh) max_thresh = thresh_d2[2];
                    if (thresh_d2[3] > max_thresh) max_thresh = thresh_d2[3];
                }
            } else {
                const double dl = seg_box_to_box_dist_sq_f64(qmin_x, qmax_x, qmin_y, qmax_y, nd_p[nd.left]);
                const double dr = seg_box_to_box_dist_sq_f64(qmin_x, qmax_x, qmin_y, qmax_y, nd_p[nd.right]);
                if (dl <= dr) {
                    if (dr <= max_thresh) stack[sp++] = {nd.right, dr};
                    if (dl <= max_thresh) stack[sp++] = {nd.left, dl};
                } else {
                    if (dl <= max_thresh) stack[sp++] = {nd.left, dl};
                    if (dr <= max_thresh) stack[sp++] = {nd.right, dr};
                }
            }
        }

        float d[4];
        for (int c = 0; c < 4; ++c) {
            warm_k[c] = best_k[c];
            d[c] = finalize_seg_bvh_corner_sd(px[c], py[c], best_dist[c], best_rt[c], best_k[c], bvh);
        }
        if (seed_t0_k && !saved_t0) {
            for (int c = 0; c < 4; ++c) seed_t0_k[c] = best_k[c];
            saved_t0 = true;
        }
        float res_v;
        if (std::isnan(d[0]) || std::isnan(d[1]) || std::isnan(d[2]) || std::isnan(d[3])) {
            res_v = std::numeric_limits<float>::quiet_NaN();
        } else {
            const float m01 = (d[0] >= d[1]) ? d[0] : d[1];
            const float m23 = (d[2] >= d[3]) ? d[2] : d[3];
            res_v = (m01 >= m23) ? m01 : m23;
        }
        out_row[t] = res_v;
        if (ref_valid_row[t] && res_v > offroad_thresh) any_offroad = true;
        has_prev = true;
        prev_x = x; prev_y = y; prev_h = h; prev_out = res_v;
    }
    return any_offroad;
}

BBX_TARGET_AVX2 static bool wosac_road_edge_one_row_avx2(
        int64_t T,
        const float* __restrict__ cx_row,
        const float* __restrict__ cy_row,
        const float* __restrict__ h_row,
        float l2,
        float w2,
        const bool* __restrict__ v_row,
        const bool* __restrict__ ref_valid_row,
        float offroad_thresh,
        const SegBvh& bvh,
        float* __restrict__ out_row,
        int32_t* __restrict__ seed_t0_k = nullptr) {
    const SegBvhNode* nd_p = bvh.nodes.data();
    const float* os_x = bvh.o_sx.data(); const float* os_y = bvh.o_sy.data();
    const float* oe_x = bvh.o_ex.data(); const float* oe_y = bvh.o_ey.data();
    const float* oi_d = bvh.o_invd.data();
    const int32_t* oo_p = bvh.o_orig.data();
    const int32_t S32 = static_cast<int32_t>(bvh.S);
    const __m256 v0 = _mm256_setzero_ps();
    const __m256 v1 = _mm256_set1_ps(1.0f);

    struct StackItem { int32_t nid; double dist_sq; };
    StackItem stack[64];

    int32_t warm_k[4] = {
        seed_t0_k ? seed_t0_k[0] : -1,
        seed_t0_k ? seed_t0_k[1] : -1,
        seed_t0_k ? seed_t0_k[2] : -1,
        seed_t0_k ? seed_t0_k[3] : -1
    };
    bool saved_t0 = false;
    bool has_prev = false;
    float prev_x = 0.0f, prev_y = 0.0f, prev_h = 0.0f, prev_out = 0.0f;
    bool any_offroad = false;

    for (int64_t t = 0; t < T; ++t) {
        if (v_row != nullptr && !v_row[t]) {
            out_row[t] = -1e10f;
            continue;
        }
        const float x = cx_row[t];
        const float y = cy_row[t];
        const float h = h_row[t];
        if (has_prev && x == prev_x && y == prev_y && h == prev_h) {
            out_row[t] = prev_out;
            if (ref_valid_row[t] && prev_out > offroad_thresh) any_offroad = true;
            continue;
        }
        const float cf = std::cos(h);
        const float sf = std::sin(h);
        const float lc = l2 * cf, ls = l2 * sf;
        const float wc = w2 * cf, ws = w2 * sf;

        const float px[4] = {(lc - ws) + x, (-lc - ws) + x, (-lc + ws) + x, (lc + ws) + x};
        const float py[4] = {(ls + wc) + y, (-ls + wc) + y, (-ls - wc) + y, (ls - wc) + y};
        if (!std::isfinite(px[0]) || !std::isfinite(py[0]) ||
            !std::isfinite(px[1]) || !std::isfinite(py[1]) ||
            !std::isfinite(px[2]) || !std::isfinite(py[2]) ||
            !std::isfinite(px[3]) || !std::isfinite(py[3])) {
            out_row[t] = std::numeric_limits<float>::quiet_NaN();
            continue;
        }

        float best_dist[4] = {
            std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()
        };
        float best_d2_hi[4] = {
            std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()
        };
        float best_rt[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int32_t best_k[4] = {0, 0, 0, 0};
        double thresh_d2[4] = {
            std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(),
            std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()
        };

        int32_t uniq_wk[4];
        int n_wk = 0;
        for (int c = 0; c < 4; ++c) {
            const int32_t wk = warm_k[c];
            if (wk < 0 || wk >= S32) continue;
            bool dup = false;
            for (int u = 0; u < n_wk; ++u) {
                if (uniq_wk[u] == wk) { dup = true; break; }
            }
            if (!dup) uniq_wk[n_wk++] = wk;
        }
        for (int u = 0; u < n_wk; ++u) {
            const int32_t wk = uniq_wk[u];
            for (int c = 0; c < 4; ++c) {
                seg_bvh_try_exact_update(
                    px[c], py[c], wk, bvh, best_dist[c], best_d2_hi[c], best_rt[c], best_k[c], thresh_d2[c]);
            }
        }

        double max_thresh = thresh_d2[0];
        if (thresh_d2[1] > max_thresh) max_thresh = thresh_d2[1];
        if (thresh_d2[2] > max_thresh) max_thresh = thresh_d2[2];
        if (thresh_d2[3] > max_thresh) max_thresh = thresh_d2[3];

        const double px_d[4] = {
            static_cast<double>(px[0]), static_cast<double>(px[1]),
            static_cast<double>(px[2]), static_cast<double>(px[3])
        };
        const double py_d[4] = {
            static_cast<double>(py[0]), static_cast<double>(py[1]),
            static_cast<double>(py[2]), static_cast<double>(py[3])
        };
        double qmin_x = px_d[0], qmax_x = px_d[0], qmin_y = py_d[0], qmax_y = py_d[0];
        for (int c = 1; c < 4; ++c) {
            if (px_d[c] < qmin_x) qmin_x = px_d[c];
            if (px_d[c] > qmax_x) qmax_x = px_d[c];
            if (py_d[c] < qmin_y) qmin_y = py_d[c];
            if (py_d[c] > qmax_y) qmax_y = py_d[c];
        }

        const __m256 vpx[4] = {
            _mm256_set1_ps(px[0]), _mm256_set1_ps(px[1]),
            _mm256_set1_ps(px[2]), _mm256_set1_ps(px[3])
        };
        const __m256 vpy[4] = {
            _mm256_set1_ps(py[0]), _mm256_set1_ps(py[1]),
            _mm256_set1_ps(py[2]), _mm256_set1_ps(py[3])
        };
        __m256 vbest[4] = {
            _mm256_set1_ps(best_d2_hi[0]), _mm256_set1_ps(best_d2_hi[1]),
            _mm256_set1_ps(best_d2_hi[2]), _mm256_set1_ps(best_d2_hi[3])
        };

        int sp = 0;
        stack[sp++] = {0, 0.0};
        while (sp > 0) {
            const StackItem cur = stack[--sp];
            if (cur.dist_sq > max_thresh) continue;
            const SegBvhNode& nd = nd_p[cur.nid];
            if (nd.left < 0) {
                int active_mask = 0;
                for (int c = 0; c < 4; ++c) {
                    if (seg_box_dist_sq_f64(px_d[c], py_d[c], nd) <= thresh_d2[c]) {
                        active_mask |= (1 << c);
                    }
                }
                if (active_mask == 0) continue;

                const int32_t start = nd.right;
                const int32_t end = start + nd.count;
                bool changed = false;
                for (int32_t i = start; i < end; i += 8) {
                    const int32_t rem = end - i;
                    const int valid_mask = (rem >= 8) ? 0xFF : ((1 << rem) - 1);
                    const __m256 vsx = _mm256_loadu_ps(os_x + i);
                    const __m256 vsy = _mm256_loadu_ps(os_y + i);
                    const __m256 vex = _mm256_loadu_ps(oe_x + i);
                    const __m256 vey = _mm256_loadu_ps(oe_y + i);
                    const __m256 vinv = _mm256_loadu_ps(oi_d + i);
                    int am = active_mask;
                    while (am != 0) {
                        const int c = __builtin_ctz(static_cast<unsigned int>(am));
                        am &= am - 1;
                        const __m256 spx = _mm256_sub_ps(vpx[c], vsx);
                        const __m256 spy = _mm256_sub_ps(vpy[c], vsy);
                        const __m256 rt = _mm256_mul_ps(
                            _mm256_add_ps(_mm256_mul_ps(spx, vex), _mm256_mul_ps(spy, vey)), vinv);
                        const __m256 tc = _mm256_min_ps(v1, _mm256_max_ps(v0, rt));
                        const __m256 dx = _mm256_sub_ps(spx, _mm256_mul_ps(vex, tc));
                        const __m256 dy = _mm256_sub_ps(spy, _mm256_mul_ps(vey, tc));
                        const __m256 d2 = _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy));
                        int mask = _mm256_movemask_ps(_mm256_cmp_ps(d2, vbest[c], _CMP_NGT_UQ)) & valid_mask;
                        if (mask != 0) {
                            while (mask != 0) {
                                const int lane = __builtin_ctz(static_cast<unsigned int>(mask));
                                mask &= mask - 1;
                                const int32_t ok = oo_p[i + lane];
                                if (seg_bvh_try_exact_update(
                                        px[c], py[c], ok, bvh,
                                        best_dist[c], best_d2_hi[c], best_rt[c], best_k[c], thresh_d2[c])) {
                                    vbest[c] = _mm256_set1_ps(best_d2_hi[c]);
                                    changed = true;
                                }
                            }
                        }
                    }
                }
                if (changed) {
                    max_thresh = thresh_d2[0];
                    if (thresh_d2[1] > max_thresh) max_thresh = thresh_d2[1];
                    if (thresh_d2[2] > max_thresh) max_thresh = thresh_d2[2];
                    if (thresh_d2[3] > max_thresh) max_thresh = thresh_d2[3];
                }
            } else {
                const double dl = seg_box_to_box_dist_sq_f64(qmin_x, qmax_x, qmin_y, qmax_y, nd_p[nd.left]);
                const double dr = seg_box_to_box_dist_sq_f64(qmin_x, qmax_x, qmin_y, qmax_y, nd_p[nd.right]);
                if (dl <= dr) {
                    if (dr <= max_thresh) stack[sp++] = {nd.right, dr};
                    if (dl <= max_thresh) stack[sp++] = {nd.left, dl};
                } else {
                    if (dl <= max_thresh) stack[sp++] = {nd.left, dl};
                    if (dr <= max_thresh) stack[sp++] = {nd.right, dr};
                }
            }
        }

        float d[4];
        for (int c = 0; c < 4; ++c) {
            warm_k[c] = best_k[c];
            d[c] = finalize_seg_bvh_corner_sd(px[c], py[c], best_dist[c], best_rt[c], best_k[c], bvh);
        }
        if (seed_t0_k && !saved_t0) {
            for (int c = 0; c < 4; ++c) seed_t0_k[c] = best_k[c];
            saved_t0 = true;
        }
        float res_v;
        if (std::isnan(d[0]) || std::isnan(d[1]) || std::isnan(d[2]) || std::isnan(d[3])) {
            res_v = std::numeric_limits<float>::quiet_NaN();
        } else {
            const float m01 = (d[0] >= d[1]) ? d[0] : d[1];
            const float m23 = (d[2] >= d[3]) ? d[2] : d[3];
            res_v = (m01 >= m23) ? m01 : m23;
        }
        out_row[t] = res_v;
        if (ref_valid_row[t] && res_v > offroad_thresh) any_offroad = true;
        has_prev = true;
        prev_x = x; prev_y = y; prev_h = h; prev_out = res_v;
    }
    return any_offroad;
}
#endif

BBX_NO_FMA static bool wosac_road_edge_one_row_scalar(
        int64_t T,
        const float* __restrict__ cx_row,
        const float* __restrict__ cy_row,
        const float* __restrict__ h_row,
        float l2,
        float w2,
        const bool* __restrict__ v_row,
        const bool* __restrict__ ref_valid_row,
        float offroad_thresh,
        const SegBvh& bvh,
        float* __restrict__ out_row,
        int32_t* __restrict__ seed_t0_k = nullptr) {
    int32_t warm_k[4] = {
        seed_t0_k ? seed_t0_k[0] : -1,
        seed_t0_k ? seed_t0_k[1] : -1,
        seed_t0_k ? seed_t0_k[2] : -1,
        seed_t0_k ? seed_t0_k[3] : -1
    };
    bool saved_t0 = false;
    bool has_prev = false;
    float prev_x = 0.0f, prev_y = 0.0f, prev_h = 0.0f, prev_out = 0.0f;
    bool any_offroad = false;

    for (int64_t t = 0; t < T; ++t) {
        if (v_row != nullptr && !v_row[t]) {
            out_row[t] = -1e10f;
            continue;
        }
        const float x = cx_row[t];
        const float y = cy_row[t];
        const float h = h_row[t];
        if (has_prev && x == prev_x && y == prev_y && h == prev_h) {
            out_row[t] = prev_out;
            if (ref_valid_row[t] && prev_out > offroad_thresh) any_offroad = true;
            continue;
        }
        const float cf = std::cos(h);
        const float sf = std::sin(h);
        const float lc = l2 * cf, ls = l2 * sf;
        const float wc = w2 * cf, ws = w2 * sf;

        const float d0 = query_seg_bvh_point((lc - ws) + x, (ls + wc) + y, bvh, warm_k[0]);
        const float d1 = query_seg_bvh_point((-lc - ws) + x, (-ls + wc) + y, bvh, warm_k[1]);
        const float d2 = query_seg_bvh_point((-lc + ws) + x, (-ls - wc) + y, bvh, warm_k[2]);
        const float d3 = query_seg_bvh_point((lc + ws) + x, (ls - wc) + y, bvh, warm_k[3]);
        if (seed_t0_k && !saved_t0) {
            for (int c = 0; c < 4; ++c) seed_t0_k[c] = warm_k[c];
            saved_t0 = true;
        }

        float res_v;
        if (std::isnan(d0) || std::isnan(d1) || std::isnan(d2) || std::isnan(d3)) {
            res_v = std::numeric_limits<float>::quiet_NaN();
        } else {
            const float m01 = (d0 >= d1) ? d0 : d1;
            const float m23 = (d2 >= d3) ? d2 : d3;
            res_v = (m01 >= m23) ? m01 : m23;
        }
        out_row[t] = res_v;
        if (ref_valid_row[t] && res_v > offroad_thresh) any_offroad = true;
        has_prev = true;
        prev_x = x; prev_y = y; prev_h = h; prev_out = res_v;
    }
    return any_offroad;
}

BBX_NO_FMA std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> wosac_map_batch_cpu(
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
        torch::Tensor eval_scen_order,
        torch::Tensor scen_ev_starts,
        torch::Tensor scen_ev_ends,
        torch::Tensor poly_x,
        torch::Tensor poly_y,
        torch::Tensor poly_lengths,
        torch::Tensor poly_pt_offsets,
        torch::Tensor poly_order,
        torch::Tensor scen_pl_starts,
        torch::Tensor scen_pl_ends,
        int64_t R_sim_use,
        double cycle_tolerance,
        double offroad_threshold,
        int64_t num_workers) {
    TORCH_CHECK(sim_x.device().is_cpu() && sim_y.device().is_cpu() && sim_heading.device().is_cpu() &&
                ref_x.device().is_cpu() && ref_y.device().is_cpu() && ref_heading.device().is_cpu() &&
                ref_valid.device().is_cpu() && length.device().is_cpu() && width.device().is_cpu() &&
                eval_indices.device().is_cpu() && eval_scen_order.device().is_cpu() &&
                scen_ev_starts.device().is_cpu() && scen_ev_ends.device().is_cpu() &&
                poly_x.device().is_cpu() && poly_y.device().is_cpu() &&
                poly_lengths.device().is_cpu() && poly_pt_offsets.device().is_cpu() &&
                poly_order.device().is_cpu() && scen_pl_starts.device().is_cpu() &&
                scen_pl_ends.device().is_cpu(),
                "wosac_map_batch_cpu expects CPU tensors");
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
    auto ev_ord_c = eval_scen_order.to(torch::kInt64).contiguous();
    auto sev_s_c = scen_ev_starts.to(torch::kInt64).contiguous();
    auto sev_e_c = scen_ev_ends.to(torch::kInt64).contiguous();
    auto px_c = poly_x.to(torch::kFloat32).contiguous();
    auto py_c = poly_y.to(torch::kFloat32).contiguous();
    auto pl_len_c = poly_lengths.to(torch::kInt64).contiguous();
    auto pl_off_c = poly_pt_offsets.to(torch::kInt64).contiguous();
    auto pl_ord_c = poly_order.to(torch::kInt64).contiguous();
    auto spl_s_c = scen_pl_starts.to(torch::kInt64).contiguous();
    auto spl_e_c = scen_pl_ends.to(torch::kInt64).contiguous();

    TORCH_CHECK(sx_c.dim() == 3 && sy_c.sizes() == sx_c.sizes() &&
                sh_c.dim() == 3 && sh_c.size(0) == sx_c.size(0) && sh_c.size(2) == sx_c.size(2) &&
                (sh_c.size(1) == sx_c.size(1) || sh_c.size(1) == 1),
                "sim_x, sim_y must be 3D (N, R, T) and sim_heading must be (N, R, T) or (N, 1, T)");
    const int64_t N = sx_c.size(0);
    const int64_t R_sim_full = sx_c.size(1);
    const int64_t R_h_full = sh_c.size(1);
    const int64_t T = sx_c.size(2);
    auto check_ref_shape = [&](const torch::Tensor& t, const char* name) {
        const bool ok = (t.dim() == 3 && t.size(0) == N && t.size(1) == 1 && t.size(2) == T) ||
                        (t.dim() == 2 && t.size(0) == N && t.size(1) == T);
        TORCH_CHECK(ok, name, " must have shape (N, 1, T) or (N, T)");
    };
    check_ref_shape(rx_c, "ref_x");
    check_ref_shape(ry_c, "ref_y");
    check_ref_shape(rh_c, "ref_heading");
    check_ref_shape(rv_c, "ref_valid");
    TORCH_CHECK((len_c.dim() == 1 && len_c.size(0) == N) || (len_c.dim() == 2 && len_c.size(0) == N && len_c.size(1) == 1),
                "length must have shape (N,) or (N, 1)");
    TORCH_CHECK((wid_c.dim() == 1 && wid_c.size(0) == N) || (wid_c.dim() == 2 && wid_c.size(0) == N && wid_c.size(1) == 1),
                "width must have shape (N,) or (N, 1)");
    TORCH_CHECK(ev_idx_c.dim() == 1, "eval_indices must be 1D");
    const int64_t E = ev_idx_c.size(0);
    TORCH_CHECK(ev_ord_c.dim() == 1 && ev_ord_c.size(0) == E, "eval_scen_order must have shape (E,)");
    TORCH_CHECK(sev_s_c.dim() == 1 && sev_e_c.dim() == 1 && sev_s_c.size(0) == sev_e_c.size(0),
                "scen_ev_starts and scen_ev_ends must be 1D with equal length");
    const int64_t S = sev_s_c.size(0);
    TORCH_CHECK(spl_s_c.dim() == 1 && spl_e_c.dim() == 1 && spl_s_c.size(0) == S && spl_e_c.size(0) == S,
                "scen_pl_starts and scen_pl_ends must have shape (S,)");
    TORCH_CHECK(px_c.dim() == 1 && py_c.dim() == 1 && px_c.size(0) == py_c.size(0),
                "poly_x and poly_y must be 1D with equal length");
    TORCH_CHECK(pl_len_c.dim() == 1 && pl_off_c.dim() == 1 && pl_ord_c.dim() == 1 &&
                pl_len_c.size(0) == pl_off_c.size(0) && pl_len_c.size(0) == pl_ord_c.size(0),
                "poly_lengths, poly_pt_offsets, poly_order must be 1D with equal length");
    const int64_t num_polys = pl_len_c.size(0);
    TORCH_CHECK(R_sim_use >= 1 && R_sim_use <= R_sim_full, "Invalid R_sim_use");

    const int64_t* ev_idx_p = ev_idx_c.data_ptr<int64_t>();
    const int64_t* ev_ord_p = ev_ord_c.data_ptr<int64_t>();
    const int64_t* sev_s_p = sev_s_c.data_ptr<int64_t>();
    const int64_t* sev_e_p = sev_e_c.data_ptr<int64_t>();
    const int64_t* pl_ord_p = pl_ord_c.data_ptr<int64_t>();
    const int64_t* spl_s_p = spl_s_c.data_ptr<int64_t>();
    const int64_t* spl_e_p = spl_e_c.data_ptr<int64_t>();
    for (int64_t e = 0; e < E; ++e) {
        TORCH_CHECK(ev_idx_p[e] >= 0 && ev_idx_p[e] < N, "eval_indices out of bounds");
        TORCH_CHECK(ev_ord_p[e] >= 0 && ev_ord_p[e] < E, "eval_scen_order out of bounds");
    }
    for (int64_t s = 0; s < S; ++s) {
        TORCH_CHECK(sev_s_p[s] >= 0 && sev_s_p[s] <= sev_e_p[s] && sev_e_p[s] <= E,
                    "scen_ev_starts/ends out of bounds");
        TORCH_CHECK(spl_s_p[s] >= 0 && spl_s_p[s] <= spl_e_p[s] && spl_e_p[s] <= num_polys,
                    "scen_pl_starts/ends out of bounds");
    }
    for (int64_t pi = 0; pi < num_polys; ++pi) {
        TORCH_CHECK(pl_ord_p[pi] >= 0 && pl_ord_p[pi] < num_polys, "poly_order out of bounds");
    }

    auto fopts = torch::TensorOptions().dtype(torch::kFloat32);
    auto bopts = torch::TensorOptions().dtype(torch::kBool);
    auto sim_dist = torch::empty({E, R_sim_use, T}, fopts);
    auto sim_off = torch::empty({E, R_sim_use}, bopts);
    auto ref_dist = torch::empty({E, 1, T}, fopts);
    auto ref_off = torch::empty({E, 1}, bopts);
    if (E == 0 || T == 0) {
        sim_off.zero_();
        ref_off.zero_();
        return {sim_dist, sim_off, ref_dist, ref_off};
    }

    const float* sx_p = sx_c.data_ptr<float>();
    const float* sy_p = sy_c.data_ptr<float>();
    const float* sh_p = sh_c.data_ptr<float>();
    const float* rx_p = rx_c.data_ptr<float>();
    const float* ry_p = ry_c.data_ptr<float>();
    const float* rh_p = rh_c.data_ptr<float>();
    const bool* rv_p = rv_c.data_ptr<bool>();
    const float* len_p = len_c.data_ptr<float>();
    const float* wid_p = wid_c.data_ptr<float>();
    const float* px_p = px_c.data_ptr<float>();
    const float* py_p = py_c.data_ptr<float>();
    const int64_t num_pts = px_c.size(0);
    const int64_t* pl_len_p = pl_len_c.data_ptr<int64_t>();
    const int64_t* pl_off_p = pl_off_c.data_ptr<int64_t>();

    float* sd_p = sim_dist.data_ptr<float>();
    bool* so_p = sim_off.data_ptr<bool>();
    float* rd_p = ref_dist.data_ptr<float>();
    bool* ro_p = ref_off.data_ptr<bool>();

    const float off_thr = static_cast<float>(offroad_threshold);
    if (S == 0) {
        bbx_parallel_for_chunks(E, num_workers, 32, [&](int64_t e0, int64_t e1, int64_t) {
            for (int64_t e = e0; e < e1; ++e) {
                const int64_t orig_n = ev_idx_p[e];
                const bool* rv_row = rv_p + orig_n * T;
                bool any_valid = false;
                for (int64_t t = 0; t < T; ++t) {
                    if (rv_row[t]) { any_valid = true; break; }
                }
                const bool off_sim = any_valid && (1e10f > off_thr);
                for (int64_t r = 0; r < R_sim_use; ++r) {
                    float* dst = sd_p + (e * R_sim_use + r) * T;
                    for (int64_t t = 0; t < T; ++t) dst[t] = 1e10f;
                    so_p[e * R_sim_use + r] = off_sim;
                }
                float* rdst = rd_p + e * T;
                bool off_ref = false;
                for (int64_t t = 0; t < T; ++t) {
                    const float v = rv_row[t] ? 1e10f : -1e10f;
                    rdst[t] = v;
                    if (rv_row[t] && v > off_thr) off_ref = true;
                }
                ro_p[e] = off_ref;
            }
        });
        return {sim_dist, sim_off, ref_dist, ref_off};
    }
#if BBX_HAVE_X86_SIMD
    const bool use_avx512 = bbx_cpu_has_avx512f_avx2();
    const bool use_avx2 = bbx_cpu_has_avx2();
#endif

    // Track whether every eval row [0, E) is written by a scenario; fill uncovered rows in parallel
    std::vector<uint8_t> covered(static_cast<size_t>(E), 0u);
    int64_t covered_cnt = 0;
    for (int64_t s = 0; s < S; ++s) {
        const int64_t ev0 = sev_s_p[s], ev1 = sev_e_p[s];
        for (int64_t k = ev0; k < ev1; ++k) {
            const int64_t e = ev_ord_p[k];
            if (!covered[static_cast<size_t>(e)]) {
                covered[static_cast<size_t>(e)] = 1u;
                ++covered_cnt;
            }
        }
    }
    if (covered_cnt < E) {
        bbx_parallel_for_chunks(E, num_workers, 32, [&](int64_t e0, int64_t e1, int64_t) {
            for (int64_t e = e0; e < e1; ++e) {
                if (covered[static_cast<size_t>(e)]) continue;
                for (int64_t r = 0; r < R_sim_use; ++r) {
                    float* dst = sd_p + (e * R_sim_use + r) * T;
                    for (int64_t t = 0; t < T; ++t) dst[t] = 1e10f;
                    so_p[e * R_sim_use + r] = false;
                }
                float* rdst = rd_p + e * T;
                for (int64_t t = 0; t < T; ++t) rdst[t] = -1e10f;
                ro_p[e] = false;
            }
        });
    }

    // LPT order: heaviest scenarios (eval_agents * poly_count) first to minimize tail latency
    std::vector<int64_t> scen_lpt(static_cast<size_t>(S));
    std::iota(scen_lpt.begin(), scen_lpt.end(), 0);
    if (num_workers > 1 && S > 1) {
        std::vector<int64_t> weights(static_cast<size_t>(S));
        for (int64_t s = 0; s < S; ++s) {
            const int64_t ne = sev_e_p[s] - sev_s_p[s];
            const int64_t np = std::max<int64_t>(1, spl_e_p[s] - spl_s_p[s]);
            weights[s] = ne * np;
        }
        std::sort(scen_lpt.begin(), scen_lpt.end(), [&](int64_t a, int64_t b) {
            return weights[a] > weights[b];
        });
    }

    // Parallelize across (scenario, eval_chunk, rollout_chunk) when S < num_workers * 4
    // so heavy scenarios or single-scenario batches (e.g. pufferinter S=1, det or stoch)
    // achieve near-100% load balance while writing strictly disjoint output slices (0-ULP exact).
    const bool split_rollouts = (num_workers > 1 && S < num_workers * 4 && (R_sim_use > 1 || E >= 32));
    if (split_rollouts) {
        std::vector<SegBvh> scen_bvhs(static_cast<size_t>(S));
        std::vector<uint8_t> scen_has_bvh(static_cast<size_t>(S), 0u);
        if (S <= 4 && num_workers > 1) {
            // Parallelize INSIDE each large scenario BVH (e.g. pufferinter S=1 with ~150K segments)
            for (int64_t job_idx = 0; job_idx < S; ++job_idx) {
                const int64_t s = scen_lpt[static_cast<size_t>(job_idx)];
                const int64_t ev0 = sev_s_p[s], ev1 = sev_e_p[s];
                if (ev1 <= ev0) continue;
                const int64_t pl0 = spl_s_p[s], pl1 = spl_e_p[s];
                scen_has_bvh[static_cast<size_t>(s)] = build_seg_bvh_from_polylines_indexed(
                    px_p, py_p, num_pts, pl_len_p, pl_off_p, pl_ord_p, pl0, pl1, cycle_tolerance,
                    scen_bvhs[static_cast<size_t>(s)], num_workers) ? 1u : 0u;
            }
        } else {
            const int64_t bvh_threads = std::max<int64_t>(1, std::min<int64_t>(num_workers, S));
            bbx_parallel_for_workers(S, bvh_threads, [&](int64_t job_idx, int64_t) {
                const int64_t s = scen_lpt[static_cast<size_t>(job_idx)];
                const int64_t ev0 = sev_s_p[s], ev1 = sev_e_p[s];
                if (ev1 <= ev0) return;
                const int64_t pl0 = spl_s_p[s], pl1 = spl_e_p[s];
                scen_has_bvh[static_cast<size_t>(s)] = build_seg_bvh_from_polylines_indexed(
                    px_p, py_p, num_pts, pl_len_p, pl_off_p, pl_ord_p, pl0, pl1, cycle_tolerance,
                    scen_bvhs[static_cast<size_t>(s)], 1) ? 1u : 0u;
            });
        }

        const int64_t r_chunk = std::max<int64_t>(1, (S * R_sim_use) / (num_workers * 8));
        const int64_t target_tasks = num_workers * 4;
        const int64_t sr_tasks = std::max<int64_t>(1, S * ((R_sim_use + r_chunk - 1) / r_chunk));
        const int64_t ev_splits = (sr_tasks < target_tasks)
            ? std::max<int64_t>(1, (target_tasks + sr_tasks - 1) / sr_tasks)
            : 1;
        struct MapTask {
            int64_t s;
            int64_t ev0;
            int64_t ev1;
            int64_t r0;
            int64_t r1;
            bool do_ref;
        };
        std::vector<MapTask> tasks;
        tasks.reserve(static_cast<size_t>(sr_tasks * ev_splits));
        for (int64_t job_idx = 0; job_idx < S; ++job_idx) {
            const int64_t s = scen_lpt[static_cast<size_t>(job_idx)];
            const int64_t sev0 = sev_s_p[s], sev1 = sev_e_p[s];
            const int64_t n_ev = sev1 - sev0;
            if (n_ev <= 0) continue;
            if (!scen_has_bvh[static_cast<size_t>(s)]) {
                tasks.push_back({s, sev0, sev1, 0, R_sim_use, true});
                continue;
            }
            const int64_t ev_chunk = (ev_splits > 1)
                ? std::max<int64_t>(1, (n_ev + ev_splits - 1) / ev_splits)
                : n_ev;
            for (int64_t e0 = sev0; e0 < sev1; e0 += ev_chunk) {
                const int64_t e1 = std::min<int64_t>(sev1, e0 + ev_chunk);
                for (int64_t r0 = 0; r0 < R_sim_use; r0 += r_chunk) {
                    const int64_t r1 = std::min<int64_t>(R_sim_use, r0 + r_chunk);
                    tasks.push_back({s, e0, e1, r0, r1, r0 == 0});
                }
            }
        }
        const int64_t n_tasks = static_cast<int64_t>(tasks.size());
        const int64_t n_threads = std::max<int64_t>(1, std::min<int64_t>(num_workers, n_tasks));
        bbx_parallel_for_workers(n_tasks, n_threads, [&](int64_t t_idx, int64_t) {
            const MapTask& tk = tasks[static_cast<size_t>(t_idx)];
            const int64_t s = tk.s;
            const int64_t ev0 = tk.ev0, ev1 = tk.ev1;
            if (!scen_has_bvh[static_cast<size_t>(s)]) {
                for (int64_t k = ev0; k < ev1; ++k) {
                    const int64_t e = ev_ord_p[k];
                    const int64_t orig_n = ev_idx_p[e];
                    const bool* rv_row = rv_p + orig_n * T;
                    bool any_valid = false;
                    for (int64_t t = 0; t < T; ++t) {
                        if (rv_row[t]) { any_valid = true; break; }
                    }
                    const bool off_sim = any_valid && (1e10f > off_thr);
                    for (int64_t r = tk.r0; r < tk.r1; ++r) {
                        float* dst = sd_p + (e * R_sim_use + r) * T;
                        for (int64_t t = 0; t < T; ++t) dst[t] = 1e10f;
                        so_p[e * R_sim_use + r] = off_sim;
                    }
                    if (tk.do_ref) {
                        float* rdst = rd_p + e * T;
                        bool off_ref = false;
                        for (int64_t t = 0; t < T; ++t) {
                            const float v = rv_row[t] ? 1e10f : -1e10f;
                            rdst[t] = v;
                            if (rv_row[t] && v > off_thr) off_ref = true;
                        }
                        ro_p[e] = off_ref;
                    }
                }
                return;
            }
            const SegBvh& bvh = scen_bvhs[static_cast<size_t>(s)];
            for (int64_t k = ev0; k < ev1; ++k) {
                const int64_t e = ev_ord_p[k];
                const int64_t orig_n = ev_idx_p[e];
                const float l2 = len_p[orig_n] * 0.5f;
                const float w2 = wid_p[orig_n] * 0.5f;
                const bool* rv_row = rv_p + orig_n * T;

                int32_t seed_t0[4] = {-1, -1, -1, -1};
                for (int64_t r = tk.r0; r < tk.r1; ++r) {
                    const int64_t src_off = (orig_n * R_sim_full + r) * T;
                    const int64_t h_off = (orig_n * R_h_full + ((R_h_full == 1) ? 0 : r)) * T;
                    float* dst = sd_p + (e * R_sim_use + r) * T;
#if BBX_HAVE_X86_SIMD
                    if (use_avx512) {
                        so_p[e * R_sim_use + r] = wosac_road_edge_one_row_avx512(
                            T, sx_p + src_off, sy_p + src_off, sh_p + h_off,
                            l2, w2, nullptr, rv_row, off_thr, bvh, dst, seed_t0);
                    } else if (use_avx2) {
                        so_p[e * R_sim_use + r] = wosac_road_edge_one_row_avx2(
                            T, sx_p + src_off, sy_p + src_off, sh_p + h_off,
                            l2, w2, nullptr, rv_row, off_thr, bvh, dst, seed_t0);
                    } else
#endif
                    {
                        so_p[e * R_sim_use + r] = wosac_road_edge_one_row_scalar(
                            T, sx_p + src_off, sy_p + src_off, sh_p + h_off,
                            l2, w2, nullptr, rv_row, off_thr, bvh, dst, seed_t0);
                    }
                }

                if (tk.do_ref) {
                    const int64_t roff = orig_n * T;
                    float* rdst = rd_p + e * T;
#if BBX_HAVE_X86_SIMD
                    if (use_avx512) {
                        ro_p[e] = wosac_road_edge_one_row_avx512(
                            T, rx_p + roff, ry_p + roff, rh_p + roff,
                            l2, w2, rv_row, rv_row, off_thr, bvh, rdst, seed_t0);
                    } else if (use_avx2) {
                        ro_p[e] = wosac_road_edge_one_row_avx2(
                            T, rx_p + roff, ry_p + roff, rh_p + roff,
                            l2, w2, rv_row, rv_row, off_thr, bvh, rdst, seed_t0);
                    } else
#endif
                    {
                        ro_p[e] = wosac_road_edge_one_row_scalar(
                            T, rx_p + roff, ry_p + roff, rh_p + roff,
                            l2, w2, rv_row, rv_row, off_thr, bvh, rdst, seed_t0);
                    }
                }
            }
        });
        return {sim_dist, sim_off, ref_dist, ref_off};
    }

    const int64_t n_threads = std::max<int64_t>(1, std::min<int64_t>(num_workers, S));
    std::vector<SegBvh> thread_bvhs(static_cast<size_t>(n_threads));

    bbx_parallel_for_workers(S, n_threads, [&](int64_t job_idx, int64_t tid) {
        const int64_t s = scen_lpt[static_cast<size_t>(job_idx)];
        const int64_t ev0 = sev_s_p[s], ev1 = sev_e_p[s];
        if (ev1 <= ev0) return;
        const int64_t pl0 = spl_s_p[s], pl1 = spl_e_p[s];
        SegBvh& bvh = thread_bvhs[static_cast<size_t>(tid)];
        const bool has_bvh = build_seg_bvh_from_polylines_indexed(
            px_p, py_p, num_pts, pl_len_p, pl_off_p, pl_ord_p, pl0, pl1, cycle_tolerance, bvh);

        if (!has_bvh) {
            for (int64_t k = ev0; k < ev1; ++k) {
                const int64_t e = ev_ord_p[k];
                const int64_t orig_n = ev_idx_p[e];
                const bool* rv_row = rv_p + orig_n * T;
                bool any_valid = false;
                for (int64_t t = 0; t < T; ++t) {
                    if (rv_row[t]) { any_valid = true; break; }
                }
                const bool off_sim = any_valid && (1e10f > off_thr);
                for (int64_t r = 0; r < R_sim_use; ++r) {
                    float* dst = sd_p + (e * R_sim_use + r) * T;
                    for (int64_t t = 0; t < T; ++t) dst[t] = 1e10f;
                    so_p[e * R_sim_use + r] = off_sim;
                }
                float* rdst = rd_p + e * T;
                bool off_ref = false;
                for (int64_t t = 0; t < T; ++t) {
                    const float v = rv_row[t] ? 1e10f : -1e10f;
                    rdst[t] = v;
                    if (rv_row[t] && v > off_thr) off_ref = true;
                }
                ro_p[e] = off_ref;
            }
            return;
        }

        for (int64_t k = ev0; k < ev1; ++k) {
            const int64_t e = ev_ord_p[k];
            const int64_t orig_n = ev_idx_p[e];
            const float l2 = len_p[orig_n] * 0.5f;
            const float w2 = wid_p[orig_n] * 0.5f;
            const bool* rv_row = rv_p + orig_n * T;

            int32_t seed_t0[4] = {-1, -1, -1, -1};
            for (int64_t r = 0; r < R_sim_use; ++r) {
                const int64_t src_off = (orig_n * R_sim_full + r) * T;
                const int64_t h_off = (orig_n * R_h_full + ((R_h_full == 1) ? 0 : r)) * T;
                float* dst = sd_p + (e * R_sim_use + r) * T;
#if BBX_HAVE_X86_SIMD
                if (use_avx512) {
                    so_p[e * R_sim_use + r] = wosac_road_edge_one_row_avx512(
                        T, sx_p + src_off, sy_p + src_off, sh_p + h_off,
                        l2, w2, nullptr, rv_row, off_thr, bvh, dst, seed_t0);
                } else if (use_avx2) {
                    so_p[e * R_sim_use + r] = wosac_road_edge_one_row_avx2(
                        T, sx_p + src_off, sy_p + src_off, sh_p + h_off,
                        l2, w2, nullptr, rv_row, off_thr, bvh, dst, seed_t0);
                } else
#endif
                {
                    so_p[e * R_sim_use + r] = wosac_road_edge_one_row_scalar(
                        T, sx_p + src_off, sy_p + src_off, sh_p + h_off,
                        l2, w2, nullptr, rv_row, off_thr, bvh, dst, seed_t0);
                }
            }

            const int64_t roff = orig_n * T;
            float* rdst = rd_p + e * T;
#if BBX_HAVE_X86_SIMD
            if (use_avx512) {
                ro_p[e] = wosac_road_edge_one_row_avx512(
                    T, rx_p + roff, ry_p + roff, rh_p + roff,
                    l2, w2, rv_row, rv_row, off_thr, bvh, rdst, seed_t0);
            } else if (use_avx2) {
                ro_p[e] = wosac_road_edge_one_row_avx2(
                    T, rx_p + roff, ry_p + roff, rh_p + roff,
                    l2, w2, rv_row, rv_row, off_thr, bvh, rdst, seed_t0);
            } else
#endif
            {
                ro_p[e] = wosac_road_edge_one_row_scalar(
                    T, rx_p + roff, ry_p + roff, rh_p + roff,
                    l2, w2, rv_row, rv_row, off_thr, bvh, rdst, seed_t0);
            }
        }
    });

    return {sim_dist, sim_off, ref_dist, ref_off};
}

// Pack per-scenario flat road-edge segments + 32-segment chunk AABBs for wosac_map_batch_cuda
// Matches build_seg_bvh_from_polylines_indexed 100% bit-for-bit (0-ULP).
BBX_NO_FMA std::vector<torch::Tensor> wosac_pack_road_segments_cpu(
        torch::Tensor poly_x,
        torch::Tensor poly_y,
        torch::Tensor poly_lengths,
        torch::Tensor poly_pt_offsets,
        torch::Tensor poly_order,
        torch::Tensor scen_pl_starts,
        torch::Tensor scen_pl_ends,
        double cycle_tolerance) {
    TORCH_CHECK(poly_x.device().is_cpu() && poly_y.device().is_cpu() &&
                poly_lengths.device().is_cpu() && poly_pt_offsets.device().is_cpu() &&
                poly_order.device().is_cpu() && scen_pl_starts.device().is_cpu() &&
                scen_pl_ends.device().is_cpu(),
                "wosac_pack_road_segments_cpu expects CPU tensors");
    auto px_c = poly_x.to(torch::kFloat32).contiguous();
    auto py_c = poly_y.to(torch::kFloat32).contiguous();
    auto pl_len_c = poly_lengths.to(torch::kInt64).contiguous();
    auto pl_off_c = poly_pt_offsets.to(torch::kInt64).contiguous();
    auto pl_ord_c = poly_order.to(torch::kInt64).contiguous();
    auto spl_s_c = scen_pl_starts.to(torch::kInt64).contiguous();
    auto spl_e_c = scen_pl_ends.to(torch::kInt64).contiguous();

    const int64_t S = spl_s_c.size(0);
    const int64_t num_pts = px_c.size(0);
    const float* px_p = px_c.data_ptr<float>();
    const float* py_p = py_c.data_ptr<float>();
    const int64_t* len_p = pl_len_c.data_ptr<int64_t>();
    const int64_t* pt_off_p = pl_off_c.data_ptr<int64_t>();
    const int64_t* ord_p = pl_ord_c.data_ptr<int64_t>();
    const int64_t* spl_s_p = spl_s_c.data_ptr<int64_t>();
    const int64_t* spl_e_p = spl_e_c.data_ptr<int64_t>();

    auto i32opts = torch::TensorOptions().dtype(torch::kInt32);
    auto f32opts = torch::TensorOptions().dtype(torch::kFloat32);
    auto u8opts = torch::TensorOptions().dtype(torch::kUInt8);

    auto scen_seg_s = torch::empty({S}, i32opts);
    auto scen_seg_e = torch::empty({S}, i32opts);
    auto scen_chk_s = torch::empty({S}, i32opts);
    auto scen_chk_e = torch::empty({S}, i32opts);
    int32_t* sss_p = scen_seg_s.data_ptr<int32_t>();
    int32_t* sse_p = scen_seg_e.data_ptr<int32_t>();
    int32_t* scs_p = scen_chk_s.data_ptr<int32_t>();
    int32_t* sce_p = scen_chk_e.data_ptr<int32_t>();

    std::vector<int64_t> scen_max_len(static_cast<size_t>(S), 0);
    int64_t total_segs = 0;
    int64_t total_chks = 0;
    for (int64_t s = 0; s < S; ++s) {
        const int64_t pl0 = spl_s_p[s], pl1 = spl_e_p[s];
        int64_t sc_segs = 0;
        int64_t max_len = 0;
        for (int64_t pi = pl0; pi < pl1; ++pi) {
            const int64_t p = ord_p[pi];
            const int64_t L = len_p[p];
            if (L < 2) continue;
            const int64_t off = pt_off_p[p];
            if (off < 0 || off + L > num_pts) continue;
            if (L > max_len) max_len = L;
            sc_segs += (L - 1);
        }
        scen_max_len[static_cast<size_t>(s)] = max_len;
        sss_p[s] = static_cast<int32_t>(total_segs);
        total_segs += sc_segs;
        sse_p[s] = static_cast<int32_t>(total_segs);
        scs_p[s] = static_cast<int32_t>(total_chks);
        total_chks += (sc_segs + 31) / 32;
        sce_p[s] = static_cast<int32_t>(total_chks);
    }

    auto st_x = torch::empty({total_segs}, f32opts);
    auto st_y = torch::empty({total_segs}, f32opts);
    auto ste_x = torch::empty({total_segs}, f32opts);
    auto ste_y = torch::empty({total_segs}, f32opts);
    auto invd = torch::empty({total_segs}, f32opts);
    auto pidx = torch::empty({total_segs}, i32opts);
    auto nidx = torch::empty({total_segs}, i32opts);
    auto flags = torch::empty({total_segs}, u8opts);
    auto chk_aabb = torch::empty({total_chks, 4}, f32opts);

    float* stx_p = st_x.data_ptr<float>();
    float* sty_p = st_y.data_ptr<float>();
    float* stex_p = ste_x.data_ptr<float>();
    float* stey_p = ste_y.data_ptr<float>();
    float* invd_p = invd.data_ptr<float>();
    int32_t* pidx_p = pidx.data_ptr<int32_t>();
    int32_t* nidx_p = nidx.data_ptr<int32_t>();
    uint8_t* fl_p = flags.data_ptr<uint8_t>();
    float* aabb_p = chk_aabb.data_ptr<float>();

    const float tol_f = static_cast<float>(cycle_tolerance);
    const int64_t pack_nw = (S >= 64)
        ? std::max<int64_t>(1, std::min<int64_t>(8, static_cast<int64_t>(std::thread::hardware_concurrency())))
        : 1;
    bbx_parallel_for_chunks(S, pack_nw, 16, [&](int64_t s0, int64_t s1, int64_t) {
    for (int64_t s = s0; s < s1; ++s) {
        const int32_t seg0 = sss_p[s];
        const int32_t seg1 = sse_p[s];
        if (seg1 <= seg0) continue;
        const int64_t max_len = scen_max_len[static_cast<size_t>(s)];
        const int64_t pl0 = spl_s_p[s], pl1 = spl_e_p[s];
        int32_t seg_off = seg0;
        for (int64_t pi = pl0; pi < pl1; ++pi) {
            const int64_t p = ord_p[pi];
            const int64_t L = len_p[p];
            if (L < 2) continue;
            const int64_t pt_off = pt_off_p[p];
            if (pt_off < 0 || pt_off + L > num_pts) continue;
            const float dx_c = px_p[pt_off] - px_p[pt_off + L - 1];
            const float dy_c = py_p[pt_off] - py_p[pt_off + L - 1];
            const bool is_cyclic = (L == max_len) && (std::sqrt(dx_c * dx_c + dy_c * dy_c) < tol_f);
            const int32_t n_seg = static_cast<int32_t>(L - 1);
            const int32_t first_seg = seg_off;
            const int32_t last_seg = seg_off + n_seg - 1;
            for (int32_t j = 0; j < n_seg; ++j) {
                const int32_t idx = seg_off + j;
                const float sx = px_p[pt_off + j];
                const float sy = py_p[pt_off + j];
                const float ex = px_p[pt_off + j + 1] - sx;
                const float ey = py_p[pt_off + j + 1] - sy;
                const float dot = ex * ex + ey * ey;
                stx_p[idx] = sx;
                sty_p[idx] = sy;
                stex_p[idx] = ex;
                stey_p[idx] = ey;
                invd_p[idx] = bbx_safe_inv_dot_f32(dot);
                const bool is_first = (j == 0);
                const bool is_last = (j == n_seg - 1);
                pidx_p[idx] = is_first ? (is_cyclic ? last_seg : idx) : (idx - 1);
                nidx_p[idx] = is_last ? (is_cyclic ? first_seg : idx) : (idx + 1);
                uint8_t fl = 0u;
                if (!is_first || is_cyclic) fl |= 1u;
                if (!is_last || is_cyclic) fl |= 2u;
                fl_p[idx] = fl;
            }
            seg_off += n_seg;
        }
        for (int32_t idx = seg0; idx < seg1; ++idx) {
            const int32_t pi = pidx_p[idx];
            const int32_t ni = nidx_p[idx];
            const float ex = stex_p[idx];
            const float ey = stey_p[idx];
            uint8_t fl = fl_p[idx];
            if ((stex_p[pi] * ey - stey_p[pi] * ex) > 0.0f) fl |= 4u;
            if ((ex * stey_p[ni] - ey * stex_p[ni]) > 0.0f) fl |= 8u;
            fl_p[idx] = fl;
        }
        // Build 32-segment chunk AABBs for warp-level exact pruning on GPU
        const int32_t chk0 = scs_p[s];
        const int32_t chk1 = sce_p[s];
        for (int32_t ch = chk0; ch < chk1; ++ch) {
            const int32_t seg_c0 = seg0 + (ch - chk0) * 32;
            const int32_t seg_c1 = std::min<int32_t>(seg1, seg_c0 + 32);
            float mn_x = std::numeric_limits<float>::infinity();
            float mx_x = -std::numeric_limits<float>::infinity();
            float mn_y = std::numeric_limits<float>::infinity();
            float mx_y = -std::numeric_limits<float>::infinity();
            for (int32_t k = seg_c0; k < seg_c1; ++k) {
                const float x0 = stx_p[k], y0 = sty_p[k];
                const float x1 = x0 + stex_p[k], y1 = y0 + stey_p[k];
                const float lo_x = (x0 < x1) ? x0 : x1;
                const float hi_x = (x0 > x1) ? x0 : x1;
                const float lo_y = (y0 < y1) ? y0 : y1;
                const float hi_y = (y0 > y1) ? y0 : y1;
                if (lo_x < mn_x) mn_x = lo_x;
                if (hi_x > mx_x) mx_x = hi_x;
                if (lo_y < mn_y) mn_y = lo_y;
                if (hi_y > mx_y) mx_y = hi_y;
            }
            aabb_p[ch * 4 + 0] = mn_x;
            aabb_p[ch * 4 + 1] = mx_x;
            aabb_p[ch * 4 + 2] = mn_y;
            aabb_p[ch * 4 + 3] = mx_y;
        }
    }
    });
    return {scen_seg_s, scen_seg_e, scen_chk_s, scen_chk_e,
            st_x, st_y, ste_x, ste_y, invd, pidx, nidx, flags, chk_aabb};
}

// ============================================================================
// Exact WOSAC CPU Interaction Feature Kernels
// - wosac_distance_to_nearest_object_cpu: L1-resident bounding-circle pruning +
//   lazy trig + exact 8-vertex Minkowski sum & convex polygon signed distance.
// - wosac_time_to_collision_cpu: fused single-pass exact TTC with early yaw &
//   corridor pruning (zero 4D (E, N, R, T) tensor allocations).
// ============================================================================
struct WosacBoxCache {
    float x, y;
    float lx[4], ly[4];
    float nlx[4], nly[4];
    int start_pos, start_neg;
    float dpx, dpy;
    float dnx, dny;
    float c, s;
    uint8_t ready;
};

BBX_NO_FMA static inline void build_wosac_box_cache(
        float x, float y, float shrunk_l, float shrunk_w, float h, WosacBoxCache& bc) {
    const float c = std::cos(h);
    const float s = std::sin(h);
    bc.x = x;
    bc.y = y;
    bc.c = c;
    bc.s = s;
    const float l2 = shrunk_l * 0.5f;
    const float w2 = shrunk_w * 0.5f;
    const float lc = l2 * c, ls = l2 * s;
    const float wc = w2 * c, ws = w2 * s;

    // Store centered local corners to prevent catastrophic float32 cancellation at UTM coordinates
    bc.lx[0] = (lc - ws);  bc.ly[0] = (ls + wc);
    bc.lx[1] = (-lc - ws); bc.ly[1] = (-ls + wc);
    bc.lx[2] = (-lc + ws); bc.ly[2] = (-ls - wc);
    bc.lx[3] = (lc + ws);  bc.ly[3] = (ls - wc);

    // Lexicographic (min y, then min x) ensures the outgoing CCW edge from start_pos /
    // start_neg strictly has polar angle in [0, 90) degrees even at exact h = +-pi/2.
    int s_pos = 0, s_neg = 0;
    float min_yp = bc.ly[0], min_xp = bc.lx[0];
    bc.nlx[0] = -bc.lx[0]; bc.nly[0] = -bc.ly[0];
    float min_yn = bc.nly[0], min_xn = bc.nlx[0];
    for (int i = 1; i < 4; ++i) {
        bc.nlx[i] = -bc.lx[i];
        bc.nly[i] = -bc.ly[i];
        if (bc.ly[i] < min_yp || (bc.ly[i] == min_yp && bc.lx[i] < min_xp)) {
            min_yp = bc.ly[i]; min_xp = bc.lx[i]; s_pos = i;
        }
        if (bc.nly[i] < min_yn || (bc.nly[i] == min_yn && bc.nlx[i] < min_xn)) {
            min_yn = bc.nly[i]; min_xn = bc.nlx[i]; s_neg = i;
        }
    }
    bc.start_pos = s_pos;
    bc.start_neg = s_neg;

    const int p1 = (s_pos + 1) & 3;
    const float epx = bc.lx[p1] - bc.lx[s_pos];
    const float epy = bc.ly[p1] - bc.ly[s_pos];
    const float epl = std::sqrt(epx * epx + epy * epy);
    if (epl > 0.0f) {
        bc.dpx = epx / epl;
        bc.dpy = epy / epl;
    } else if (std::isnan(epl)) {
        bc.dpx = std::numeric_limits<float>::quiet_NaN();
        bc.dpy = std::numeric_limits<float>::quiet_NaN();
    } else {
        bc.dpx = 1.0f;
        bc.dpy = 0.0f;
    }

    const int n1 = (s_neg + 1) & 3;
    const float enx = bc.nlx[n1] - bc.nlx[s_neg];
    const float eny = bc.nly[n1] - bc.nly[s_neg];
    const float enl = std::sqrt(enx * enx + eny * eny);
    if (enl > 0.0f) {
        bc.dnx = enx / enl;
        bc.dny = eny / enl;
    } else if (std::isnan(enl)) {
        bc.dnx = std::numeric_limits<float>::quiet_NaN();
        bc.dny = std::numeric_limits<float>::quiet_NaN();
    } else {
        bc.dnx = 1.0f;
        bc.dny = 0.0f;
    }

    bc.ready = 1u;
}

BBX_NO_FMA static inline float exact_rounded_box_sd(
        const WosacBoxCache& b1, float shrink1,
        const WosacBoxCache& b2, float shrink2) {
    if (std::isnan(b1.dpx) || std::isnan(b1.dpy) || std::isnan(b2.dnx) || std::isnan(b2.dny)) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    static constexpr int kOrd1[8] = {0, 0, 1, 1, 2, 2, 3, 3};
    static constexpr int kOrd2[8] = {0, 1, 1, 2, 2, 3, 3, 0};

    const bool cond = (b1.dpx * b2.dny - b1.dpy * b2.dnx) >= 0.0f;
    const int* o1 = cond ? kOrd2 : kOrd1;
    const int* o2 = cond ? kOrd1 : kOrd2;
    const int s1 = b1.start_pos;
    const int s2 = b2.start_neg;
    const float dx_c = b1.x - b2.x;
    const float dy_c = b1.y - b2.y;

    float px[8], py[8];
    for (int m = 0; m < 8; ++m) {
        const int i1 = (s1 + o1[m]) & 3;
        const int i2 = (s2 + o2[m]) & 3;
        px[m] = (b1.lx[i1] + b2.nlx[i2]) + dx_c;
        py[m] = (b1.ly[i1] + b2.nly[i2]) + dy_c;
    }

    bool is_inside = true;
    bool has_nonzero_edge = false;
    float min_d = std::numeric_limits<float>::infinity();
    bool has_nan = false;
    for (int m = 0; m < 8; ++m) {
        const int nxt = (m + 1) & 7;
        const float evx = px[nxt] - px[m];
        const float evy = py[nxt] - py[m];
        const float elen = std::sqrt(evx * evx + evy * evy);
        const float v2qx = -px[m];
        const float v2qy = -py[m];
        const float vdist = std::sqrt(v2qx * v2qx + v2qy * v2qy);
        if (std::isnan(vdist) || std::isnan(elen)) {
            has_nan = true;
            continue;
        }
        if (vdist < min_d) min_d = vdist;
        if (elen == 0.0f) continue;
        has_nonzero_edge = true;
        const float tx = evx / elen;
        const float ty = evy / elen;
        const float nx = -ty;
        const float ny = tx;
        const float perp = -(nx * v2qx + ny * v2qy);
        if (!(perp <= 0.0f)) is_inside = false;
        const float proj = (tx * v2qx + ty * v2qy) / elen;
        if (proj >= 0.0f && proj <= 1.0f) {
            const float ed = std::fabs(perp);
            if (std::isnan(ed)) has_nan = true;
            else if (ed < min_d) min_d = ed;
        }
    }
    if (has_nan) return std::numeric_limits<float>::quiet_NaN();
    const float sd = (is_inside && has_nonzero_edge) ? -min_d : min_d;
    return sd - shrink1 - shrink2;
}

#if BBX_HAVE_X86_SIMD
BBX_TARGET_AVX2 static inline float exact_rounded_box_sd_avx2(
        const WosacBoxCache& b1, float shrink1,
        const WosacBoxCache& b2, float shrink2) {
    if (std::isnan(b1.dpx) || std::isnan(b1.dpy) || std::isnan(b2.dnx) || std::isnan(b2.dny)) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    static constexpr int kOrd1[8] = {0, 0, 1, 1, 2, 2, 3, 3};
    static constexpr int kOrd2[8] = {0, 1, 1, 2, 2, 3, 3, 0};

    const bool cond = (b1.dpx * b2.dny - b1.dpy * b2.dnx) >= 0.0f;
    const int* o1 = cond ? kOrd2 : kOrd1;
    const int* o2 = cond ? kOrd1 : kOrd2;
    const int s1 = b1.start_pos;
    const int s2 = b2.start_neg;
    const float dx_c = b1.x - b2.x;
    const float dy_c = b1.y - b2.y;

    alignas(32) float px_a[8], py_a[8];
    for (int m = 0; m < 8; ++m) {
        const int i1 = (s1 + o1[m]) & 3;
        const int i2 = (s2 + o2[m]) & 3;
        px_a[m] = (b1.lx[i1] + b2.nlx[i2]) + dx_c;
        py_a[m] = (b1.ly[i1] + b2.nly[i2]) + dy_c;
    }

    const __m256 vpx = _mm256_load_ps(px_a);
    const __m256 vpy = _mm256_load_ps(py_a);
    const __m256i rot1 = _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 0);
    const __m256 vpx_nxt = _mm256_permutevar8x32_ps(vpx, rot1);
    const __m256 vpy_nxt = _mm256_permutevar8x32_ps(vpy, rot1);

    const __m256 evx = _mm256_sub_ps(vpx_nxt, vpx);
    const __m256 evy = _mm256_sub_ps(vpy_nxt, vpy);
    const __m256 elen = _mm256_sqrt_ps(_mm256_add_ps(_mm256_mul_ps(evx, evx), _mm256_mul_ps(evy, evy)));
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 zero_edge = _mm256_cmp_ps(elen, vzero, _CMP_EQ_OQ);
    const int zero_mask = _mm256_movemask_ps(zero_edge);

    const __m256 tx = _mm256_div_ps(evx, elen);
    const __m256 ty = _mm256_div_ps(evy, elen);

    const __m256 vneg = _mm256_set1_ps(-0.0f);
    const __m256 nx = _mm256_xor_ps(ty, vneg);
    const __m256 ny = tx;
    const __m256 v2qx = _mm256_xor_ps(vpx, vneg);
    const __m256 v2qy = _mm256_xor_ps(vpy, vneg);

    const __m256 vdist = _mm256_sqrt_ps(_mm256_add_ps(_mm256_mul_ps(v2qx, v2qx), _mm256_mul_ps(v2qy, v2qy)));
    const __m256 perp = _mm256_xor_ps(_mm256_add_ps(_mm256_mul_ps(nx, v2qx), _mm256_mul_ps(ny, v2qy)), vneg);
    const __m256 proj = _mm256_div_ps(_mm256_add_ps(_mm256_mul_ps(tx, v2qx), _mm256_mul_ps(ty, v2qy)), elen);

    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m256 vabs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 vinf = _mm256_set1_ps(std::numeric_limits<float>::infinity());

    const bool is_inside = (zero_mask != 0xFF) &&
        (_mm256_movemask_ps(_mm256_or_ps(zero_edge, _mm256_cmp_ps(perp, vzero, _CMP_LE_OQ))) == 0xFF);
    const __m256 in_seg = _mm256_andnot_ps(
        zero_edge,
        _mm256_and_ps(
            _mm256_cmp_ps(proj, vzero, _CMP_GE_OQ),
            _mm256_cmp_ps(proj, vone, _CMP_LE_OQ)));
    const __m256 ed = _mm256_and_ps(perp, vabs_mask);
    const __m256 ed_eff = _mm256_blendv_ps(vinf, ed, in_seg);

    const __m256 any_nan = _mm256_or_ps(
        _mm256_or_ps(
            _mm256_cmp_ps(vdist, vdist, _CMP_UNORD_Q),
            _mm256_cmp_ps(elen, elen, _CMP_UNORD_Q)),
        _mm256_and_ps(in_seg, _mm256_cmp_ps(ed, ed, _CMP_UNORD_Q)));
    if (_mm256_movemask_ps(any_nan) != 0) {
        return std::numeric_limits<float>::quiet_NaN();
    }

    const __m256 m8 = _mm256_min_ps(vdist, ed_eff);
    const __m128 lo = _mm256_castps256_ps128(m8);
    const __m128 hi = _mm256_extractf128_ps(m8, 1);
    const __m128 m4 = _mm_min_ps(lo, hi);
    const __m128 m2 = _mm_min_ps(m4, _mm_movehl_ps(m4, m4));
    const __m128 m1 = _mm_min_ss(m2, _mm_shuffle_ps(m2, m2, 1));
    const float min_d = _mm_cvtss_f32(m1);

    const float sd = is_inside ? -min_d : min_d;
    return sd - shrink1 - shrink2;
}

BBX_TARGET_AVX512_AVX2 static void wosac_nearest_solve_timestep_avx512(
        int64_t E, int64_t RT, int64_t rt, int32_t nv,
        const int64_t* __restrict__ ev_p,
        const int64_t* __restrict__ res_e_p,
        const int32_t* __restrict__ n_to_v,
        const float* __restrict__ vx, const float* __restrict__ vy, const float* __restrict__ vh,
        const float* __restrict__ vsl, const float* __restrict__ vsw, const float* __restrict__ vshr,
        const float* __restrict__ vrmax,
        WosacBoxCache* __restrict__ bcache,
        float* __restrict__ d2_buf,
        int32_t* __restrict__ cand_buf,
        float* __restrict__ out_p) {
    if (nv <= 1) return;
    const __m512 vscale = _mm512_set1_ps(1.0002f);
    const __m512 veps = _mm512_set1_ps(1e-3f);
    const __m512 vzero = _mm512_setzero_ps();
    const __m512 vneg1 = _mm512_set1_ps(-1.0f);

    for (int64_t e = 0; e < E; ++e) {
        const int64_t orig_e = ev_p[e];
        const int32_t se = n_to_v[orig_e];
        if (se < 0) continue;
        const int64_t out_row = res_e_p ? res_e_p[e] : e;
        const float ex = vx[se], ey = vy[se];
        const float rmax_e = vrmax[se];

        const __m512 vex = _mm512_set1_ps(ex);
        const __m512 vey = _mm512_set1_ps(ey);
        float best_d2 = std::numeric_limits<float>::infinity();
        int32_t best_k = (se == 0) ? 1 : 0;
        __m512 vbest = _mm512_set1_ps(best_d2);
        for (int32_t k = 0; k < nv; k += 16) {
            const __m512 dx = _mm512_sub_ps(vex, _mm512_loadu_ps(vx + k));
            const __m512 dy = _mm512_sub_ps(vey, _mm512_loadu_ps(vy + k));
            const __m512 d2 = _mm512_add_ps(_mm512_mul_ps(dx, dx), _mm512_mul_ps(dy, dy));
            _mm512_storeu_ps(d2_buf + k, d2);
            const int rem = nv - k;
            uint32_t valid_mask = (rem >= 16) ? 0xFFFFu : ((1u << rem) - 1u);
            if (se >= k && se < k + 16) valid_mask &= ~(1u << (se - k));
            uint32_t mask = static_cast<uint32_t>(_mm512_cmp_ps_mask(d2, vbest, _CMP_LT_OQ)) & valid_mask;
            if (mask != 0) {
                while (mask != 0) {
                    const int lane = __builtin_ctz(mask);
                    mask &= mask - 1u;
                    const int32_t idx = k + lane;
                    const float v = d2_buf[idx];
                    if (v < best_d2) {
                        best_d2 = v;
                        best_k = idx;
                    }
                }
                vbest = _mm512_set1_ps(best_d2);
            }
        }

        if (!bcache[se].ready) {
            build_wosac_box_cache(ex, ey, vsl[se], vsw[se], vh[se], bcache[se]);
        }
        if (!bcache[best_k].ready) {
            build_wosac_box_cache(vx[best_k], vy[best_k], vsl[best_k], vsw[best_k], vh[best_k], bcache[best_k]);
        }
        float best_sd = exact_rounded_box_sd_avx2(bcache[se], vshr[se], bcache[best_k], vshr[best_k]);
        if (std::isnan(best_sd)) {
            out_p[out_row * RT + rt] = best_sd;
            continue;
        }
        if (best_sd > 1e10f) best_sd = 1e10f;

        const float ulp_pad = 8.0f * std::numeric_limits<float>::epsilon() *
            std::max(std::fabs(ex), std::fabs(ey));
        const __m512 vtb = _mm512_set1_ps(best_sd + 1e-4f + rmax_e + ulp_pad);
        int32_t nc = 0;
        for (int32_t k = 0; k < nv; k += 16) {
            const __m512 vd2 = _mm512_loadu_ps(d2_buf + k);
            const __m512 vlim = _mm512_add_ps(vtb, _mm512_loadu_ps(vrmax + k));
            const __m512 vlim_hi = _mm512_add_ps(_mm512_mul_ps(vlim, vscale), veps);
            const __mmask16 neg_lim = _mm512_cmp_ps_mask(vlim_hi, vzero, _CMP_LT_OQ);
            const __m512 vlim2 = _mm512_mul_ps(vlim_hi, vlim_hi);
            const __m512 vthresh2 = _mm512_mask_blend_ps(neg_lim, vlim2, vneg1);
            const __mmask16 pruned = _mm512_cmp_ps_mask(vd2, vthresh2, _CMP_GT_OQ);
            const int rem = nv - k;
            uint32_t valid_mask = (rem >= 16) ? 0xFFFFu : ((1u << rem) - 1u);
            if (se >= k && se < k + 16) valid_mask &= ~(1u << (se - k));
            if (best_k >= k && best_k < k + 16) valid_mask &= ~(1u << (best_k - k));
            uint32_t keep = (~static_cast<uint32_t>(pruned)) & valid_mask;
            while (keep != 0) {
                const int lane = __builtin_ctz(keep);
                keep &= keep - 1u;
                cand_buf[nc++] = k + lane;
            }
        }

        for (int32_t ci = 0; ci < nc; ++ci) {
            const int32_t k = cand_buf[ci];
            const float lim_hi = (best_sd + 1e-4f + rmax_e + vrmax[k] + ulp_pad) * 1.0002f + 1e-3f;
            const float thresh2 = (lim_hi < 0.0f) ? -1.0f : (lim_hi * lim_hi);
            if (d2_buf[k] > thresh2) continue;
            if (!bcache[k].ready) {
                build_wosac_box_cache(vx[k], vy[k], vsl[k], vsw[k], vh[k], bcache[k]);
            }
            const float sd = exact_rounded_box_sd_avx2(bcache[se], vshr[se], bcache[k], vshr[k]);
            if (std::isnan(sd)) {
                best_sd = sd;
                break;
            }
            if (sd < best_sd) {
                best_sd = sd;
            }
        }
        out_p[out_row * RT + rt] = best_sd;
    }
}

BBX_TARGET_AVX2 static void wosac_nearest_solve_timestep_avx2(
        int64_t E, int64_t RT, int64_t rt, int32_t nv,
        const int64_t* __restrict__ ev_p,
        const int64_t* __restrict__ res_e_p,
        const int32_t* __restrict__ n_to_v,
        const float* __restrict__ vx, const float* __restrict__ vy, const float* __restrict__ vh,
        const float* __restrict__ vsl, const float* __restrict__ vsw, const float* __restrict__ vshr,
        const float* __restrict__ vrmax,
        WosacBoxCache* __restrict__ bcache,
        float* __restrict__ d2_buf,
        int32_t* __restrict__ cand_buf,
        float* __restrict__ out_p) {
    if (nv <= 1) return;
    const __m256 vscale = _mm256_set1_ps(1.0002f);
    const __m256 veps = _mm256_set1_ps(1e-3f);
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vneg1 = _mm256_set1_ps(-1.0f);

    for (int64_t e = 0; e < E; ++e) {
        const int64_t orig_e = ev_p[e];
        const int32_t se = n_to_v[orig_e];
        if (se < 0) continue;
        const int64_t out_row = res_e_p ? res_e_p[e] : e;
        const float ex = vx[se], ey = vy[se];
        const float rmax_e = vrmax[se];

        const __m256 vex = _mm256_set1_ps(ex);
        const __m256 vey = _mm256_set1_ps(ey);
        float best_d2 = std::numeric_limits<float>::infinity();
        int32_t best_k = (se == 0) ? 1 : 0;
        __m256 vbest = _mm256_set1_ps(best_d2);
        for (int32_t k = 0; k < nv; k += 8) {
            const __m256 dx = _mm256_sub_ps(vex, _mm256_loadu_ps(vx + k));
            const __m256 dy = _mm256_sub_ps(vey, _mm256_loadu_ps(vy + k));
            const __m256 d2 = _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy));
            _mm256_storeu_ps(d2_buf + k, d2);
            const int rem = nv - k;
            int valid_mask = (rem >= 8) ? 0xFF : ((1 << rem) - 1);
            if (se >= k && se < k + 8) valid_mask &= ~(1 << (se - k));
            int mask = _mm256_movemask_ps(_mm256_cmp_ps(d2, vbest, _CMP_LT_OQ)) & valid_mask;
            if (mask != 0) {
                while (mask != 0) {
                    const int lane = __builtin_ctz(static_cast<unsigned int>(mask));
                    mask &= mask - 1;
                    const int32_t idx = k + lane;
                    const float v = d2_buf[idx];
                    if (v < best_d2) {
                        best_d2 = v;
                        best_k = idx;
                    }
                }
                vbest = _mm256_set1_ps(best_d2);
            }
        }

        if (!bcache[se].ready) {
            build_wosac_box_cache(ex, ey, vsl[se], vsw[se], vh[se], bcache[se]);
        }
        if (!bcache[best_k].ready) {
            build_wosac_box_cache(vx[best_k], vy[best_k], vsl[best_k], vsw[best_k], vh[best_k], bcache[best_k]);
        }
        float best_sd = exact_rounded_box_sd_avx2(bcache[se], vshr[se], bcache[best_k], vshr[best_k]);
        if (std::isnan(best_sd)) {
            out_p[out_row * RT + rt] = best_sd;
            continue;
        }
        if (best_sd > 1e10f) best_sd = 1e10f;

        const float ulp_pad = 8.0f * std::numeric_limits<float>::epsilon() *
            std::max(std::fabs(ex), std::fabs(ey));
        const __m256 vtb = _mm256_set1_ps(best_sd + 1e-4f + rmax_e + ulp_pad);
        int32_t nc = 0;
        for (int32_t k = 0; k < nv; k += 8) {
            const __m256 vd2 = _mm256_loadu_ps(d2_buf + k);
            const __m256 vlim = _mm256_add_ps(vtb, _mm256_loadu_ps(vrmax + k));
            const __m256 vlim_hi = _mm256_add_ps(_mm256_mul_ps(vlim, vscale), veps);
            const __m256 neg_lim = _mm256_cmp_ps(vlim_hi, vzero, _CMP_LT_OQ);
            const __m256 vlim2 = _mm256_mul_ps(vlim_hi, vlim_hi);
            const __m256 vthresh2 = _mm256_blendv_ps(vlim2, vneg1, neg_lim);
            const __m256 pruned = _mm256_cmp_ps(vd2, vthresh2, _CMP_GT_OQ);
            const int rem = nv - k;
            int valid_mask = (rem >= 8) ? 0xFF : ((1 << rem) - 1);
            if (se >= k && se < k + 8) valid_mask &= ~(1 << (se - k));
            if (best_k >= k && best_k < k + 8) valid_mask &= ~(1 << (best_k - k));
            int keep = (~_mm256_movemask_ps(pruned)) & valid_mask;
            while (keep != 0) {
                const int lane = __builtin_ctz(static_cast<unsigned int>(keep));
                keep &= keep - 1;
                cand_buf[nc++] = k + lane;
            }
        }

        for (int32_t ci = 0; ci < nc; ++ci) {
            const int32_t k = cand_buf[ci];
            const float lim_hi = (best_sd + 1e-4f + rmax_e + vrmax[k] + ulp_pad) * 1.0002f + 1e-3f;
            const float thresh2 = (lim_hi < 0.0f) ? -1.0f : (lim_hi * lim_hi);
            if (d2_buf[k] > thresh2) continue;
            if (!bcache[k].ready) {
                build_wosac_box_cache(vx[k], vy[k], vsl[k], vsw[k], vh[k], bcache[k]);
            }
            const float sd = exact_rounded_box_sd_avx2(bcache[se], vshr[se], bcache[k], vshr[k]);
            if (std::isnan(sd)) {
                best_sd = sd;
                break;
            }
            if (sd < best_sd) {
                best_sd = sd;
            }
        }
        out_p[out_row * RT + rt] = best_sd;
    }
}
#endif

BBX_NO_FMA static inline void wosac_nearest_solve_timestep(
        int64_t E, int64_t RT, int64_t rt, int32_t nv,
        const int64_t* __restrict__ ev_p,
        const int32_t* __restrict__ n_to_v,
        const float* __restrict__ vx, const float* __restrict__ vy, const float* __restrict__ vh,
        const float* __restrict__ vsl, const float* __restrict__ vsw, const float* __restrict__ vshr,
        const float* __restrict__ vrmax,
        WosacBoxCache* __restrict__ bcache,
        float* __restrict__ d2_buf,
        int32_t* __restrict__ cand_buf,
        bool use_avx2,
        float* __restrict__ out_p,
        const int64_t* __restrict__ res_e_p = nullptr,
        bool use_avx512 = false) {
    if (nv <= 1) return;
    bool has_nonfinite_h = false;
    for (int32_t k = 0; k < nv; ++k) {
        if (!std::isfinite(vh[k])) {
            has_nonfinite_h = true;
            break;
        }
    }
    if (has_nonfinite_h) {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        for (int64_t e = 0; e < E; ++e) {
            const int32_t se = n_to_v[ev_p[e]];
            if (se < 0) continue;
            const int64_t out_row = res_e_p ? res_e_p[e] : e;
            out_p[out_row * RT + rt] = qnan;
        }
        return;
    }
#if BBX_HAVE_X86_SIMD
    if (use_avx512) {
        wosac_nearest_solve_timestep_avx512(
            E, RT, rt, nv, ev_p, res_e_p, n_to_v, vx, vy, vh, vsl, vsw, vshr, vrmax,
            bcache, d2_buf, cand_buf, out_p);
        return;
    }
    if (use_avx2) {
        wosac_nearest_solve_timestep_avx2(
            E, RT, rt, nv, ev_p, res_e_p, n_to_v, vx, vy, vh, vsl, vsw, vshr, vrmax,
            bcache, d2_buf, cand_buf, out_p);
        return;
    }
#else
    (void)use_avx2;
    (void)use_avx512;
#endif
    for (int64_t e = 0; e < E; ++e) {
        const int64_t orig_e = ev_p[e];
        const int32_t se = n_to_v[orig_e];
        if (se < 0) continue;
        const int64_t out_row = res_e_p ? res_e_p[e] : e;
        const float ex = vx[se], ey = vy[se];
        const float rmax_e = vrmax[se];

        float best_d2 = std::numeric_limits<float>::infinity();
        int32_t best_k = (se == 0) ? 1 : 0;
        for (int32_t k = 0; k < nv; ++k) {
            const float dx = ex - vx[k];
            const float dy = ey - vy[k];
            const float d2 = dx * dx + dy * dy;
            d2_buf[k] = d2;
            if (k == se) continue;
            if (d2 < best_d2) {
                best_d2 = d2;
                best_k = k;
            }
        }

        if (!bcache[se].ready) {
            build_wosac_box_cache(ex, ey, vsl[se], vsw[se], vh[se], bcache[se]);
        }
        if (!bcache[best_k].ready) {
            build_wosac_box_cache(vx[best_k], vy[best_k], vsl[best_k], vsw[best_k], vh[best_k], bcache[best_k]);
        }
        float best_sd = exact_rounded_box_sd(bcache[se], vshr[se], bcache[best_k], vshr[best_k]);
        if (std::isnan(best_sd)) {
            out_p[out_row * RT + rt] = best_sd;
            continue;
        }
        if (best_sd > 1e10f) best_sd = 1e10f;

        const float ulp_pad = 8.0f * std::numeric_limits<float>::epsilon() *
            std::max(std::fabs(ex), std::fabs(ey));
        const float thresh_base = best_sd + 1e-4f + rmax_e + ulp_pad;
        int32_t nc = 0;
        for (int32_t k = 0; k < nv; ++k) {
            if (k == se || k == best_k) continue;
            const float d2 = d2_buf[k];
            const float lim_hi = (thresh_base + vrmax[k]) * 1.0002f + 1e-3f;
            const float thresh2 = (lim_hi < 0.0f) ? -1.0f : (lim_hi * lim_hi);
            if (d2 > thresh2) continue;
            cand_buf[nc++] = k;
        }

        for (int32_t ci = 0; ci < nc; ++ci) {
            const int32_t k = cand_buf[ci];
            const float lim_hi = (best_sd + 1e-4f + rmax_e + vrmax[k] + ulp_pad) * 1.0002f + 1e-3f;
            const float thresh2 = (lim_hi < 0.0f) ? -1.0f : (lim_hi * lim_hi);
            if (d2_buf[k] > thresh2) continue;
            if (!bcache[k].ready) {
                build_wosac_box_cache(vx[k], vy[k], vsl[k], vsw[k], vh[k], bcache[k]);
            }
            const float sd = exact_rounded_box_sd(bcache[se], vshr[se], bcache[k], vshr[k]);
            if (std::isnan(sd)) {
                best_sd = sd;
                break;
            }
            if (sd < best_sd) {
                best_sd = sd;
            }
        }
        out_p[out_row * RT + rt] = best_sd;
    }
}

BBX_NO_FMA torch::Tensor wosac_distance_to_nearest_object_cpu(
        torch::Tensor center_x,
        torch::Tensor center_y,
        torch::Tensor length,
        torch::Tensor width,
        torch::Tensor heading,
        torch::Tensor valid,
        torch::Tensor eval_indices,
        double corner_rounding_factor) {
    TORCH_CHECK(center_x.device().is_cpu() && center_y.device().is_cpu() &&
                length.device().is_cpu() && width.device().is_cpu() &&
                heading.device().is_cpu() && valid.device().is_cpu() &&
                eval_indices.device().is_cpu(),
                "wosac_distance_to_nearest_object_cpu expects CPU tensors");
    TORCH_CHECK(center_x.dim() == 3 && center_y.sizes() == center_x.sizes() &&
                heading.sizes() == center_x.sizes() && valid.sizes() == center_x.sizes(),
                "wosac_distance_to_nearest_object_cpu expects 3D (N, R, T) tensors");
    TORCH_CHECK(eval_indices.dim() == 1,
                "wosac_distance_to_nearest_object_cpu expects 1D eval_indices");
    TORCH_CHECK(center_x.scalar_type() == torch::kFloat32 && center_y.scalar_type() == torch::kFloat32 &&
                length.scalar_type() == torch::kFloat32 && width.scalar_type() == torch::kFloat32 &&
                heading.scalar_type() == torch::kFloat32,
                "wosac_distance_to_nearest_object_cpu expects float32 tensors");
    auto cx_c = center_x.contiguous();
    auto cy_c = center_y.contiguous();
    auto h_c = heading.contiguous();
    auto v_c = valid.to(torch::kBool).contiguous();
    auto ev_c = eval_indices.to(torch::kInt64).contiguous();
    auto len_c = length.contiguous();
    auto wid_c = width.contiguous();

    const int64_t N = cx_c.size(0);
    const int64_t R = cx_c.size(1);
    const int64_t T = cx_c.size(2);
    const int64_t E = ev_c.size(0);
    auto valid_box_dim_shape = [&](const torch::Tensor& t) {
        if (t.dim() == 2) return t.size(0) == N && t.size(1) == R;
        if (t.dim() == 3) return t.size(0) == N && t.size(1) == R && (t.size(2) == T || t.size(2) == 1);
        return false;
    };
    TORCH_CHECK(valid_box_dim_shape(len_c) && valid_box_dim_shape(wid_c),
                "wosac_distance_to_nearest_object_cpu expects length/width of shape (N, R), (N, R, 1), or (N, R, T)");
    const int64_t* ev_chk = ev_c.data_ptr<int64_t>();
    for (int64_t e = 0; e < E; ++e) {
        TORCH_CHECK(ev_chk[e] >= 0 && ev_chk[e] < N,
                    "eval_indices out of range: ", ev_chk[e], " for N=", N);
    }

    auto out = torch::full({E, R, T}, 1e10f, torch::TensorOptions().dtype(torch::kFloat32));
    if (E == 0 || N <= 1 || R == 0 || T == 0) return out;

    const bool len_3d = (len_c.dim() == 3 && len_c.size(2) == T && T > 1);
    const bool wid_3d = (wid_c.dim() == 3 && wid_c.size(2) == T && T > 1);
    const float crf_half = static_cast<float>(corner_rounding_factor * 0.5);

    const float* cx_p = cx_c.data_ptr<float>();
    const float* cy_p = cy_c.data_ptr<float>();
    const float* len_p = len_c.data_ptr<float>();
    const float* wid_p = wid_c.data_ptr<float>();
    const float* h_p = h_c.data_ptr<float>();
    const bool* v_p = v_c.data_ptr<bool>();
    const int64_t* ev_p = ev_c.data_ptr<int64_t>();
    float* out_p = out.data_ptr<float>();

    const int64_t RT = R * T;
    // Precompute constant-in-time box geometry once per (n, r) when length/width are 2D
    std::vector<float> nr_sl, nr_sw, nr_shr, nr_rmax;
    const bool const_box = (!len_3d && !wid_3d);
    if (const_box) {
        const size_t NR = static_cast<size_t>(N * R);
        nr_sl.resize(NR); nr_sw.resize(NR); nr_shr.resize(NR); nr_rmax.resize(NR);
        for (int64_t nr = 0; nr < N * R; ++nr) {
            const float l = len_p[nr];
            const float w = wid_p[nr];
            const float min_lw = (l < w) ? l : w;
            const float shr = min_lw * crf_half;
            const float sl = l - 2.0f * shr;
            const float sw = w - 2.0f * shr;
            nr_sl[nr] = sl;
            nr_sw[nr] = sw;
            nr_shr[nr] = shr;
            nr_rmax[nr] = 0.5f * std::sqrt(sl * sl + sw * sw) + shr;
        }
    }

    const bool use_avx512 = bbx_cpu_has_avx512f_avx2();
    const bool use_avx2 = bbx_cpu_has_avx2();
    const size_t N_pad = static_cast<size_t>(N) + 16;

    if (R >= 4) {
        // Parallelize over rollouts r = 0..R-1; transpose (N, T) -> L2-resident (T, N) once per rollout
        at::parallel_for(0, R, 1, [&](int64_t r0, int64_t r1) {
            const size_t TN = static_cast<size_t>(T * N);
            std::vector<float> tx(TN), ty(TN), th(TN);
            std::vector<uint8_t> tv(TN);
            std::vector<int32_t> n_to_v(static_cast<size_t>(N));
            std::vector<float> vx(N_pad, 0.0f), vy(N_pad, 0.0f), vh(N_pad, 0.0f);
            std::vector<float> vsl(N_pad, 0.0f), vsw(N_pad, 0.0f), vshr(N_pad, 0.0f), vrmax(N_pad, 0.0f);
            std::vector<float> d2_buf(N_pad, 0.0f);
            std::vector<int32_t> cand_buf(static_cast<size_t>(N));
            std::vector<WosacBoxCache> bcache(static_cast<size_t>(N));
            std::vector<float> r_sl(static_cast<size_t>(N)), r_sw(static_cast<size_t>(N));
            std::vector<float> r_shr(static_cast<size_t>(N)), r_rmax(static_cast<size_t>(N));

            for (int64_t r = r0; r < r1; ++r) {
                for (int64_t n = 0; n < N; ++n) {
                    const int64_t src_off = (n * R + r) * T;
                    const float* sx = cx_p + src_off;
                    const float* sy = cy_p + src_off;
                    const float* sh = h_p + src_off;
                    const bool* sv = v_p + src_off;
                    for (int64_t t = 0; t < T; ++t) {
                        const size_t dst = static_cast<size_t>(t * N + n);
                        tx[dst] = sx[t];
                        ty[dst] = sy[t];
                        th[dst] = sh[t];
                        tv[dst] = sv[t] ? 1u : 0u;
                    }
                    if (const_box) {
                        const int64_t nr = n * R + r;
                        r_sl[n] = nr_sl[nr]; r_sw[n] = nr_sw[nr];
                        r_shr[n] = nr_shr[nr]; r_rmax[n] = nr_rmax[nr];
                    }
                }

                for (int64_t t = 0; t < T; ++t) {
                    const size_t t_base = static_cast<size_t>(t * N);
                    const float* tx_t = tx.data() + t_base;
                    const float* ty_t = ty.data() + t_base;
                    const float* th_t = th.data() + t_base;
                    const uint8_t* tv_t = tv.data() + t_base;
                    int32_t nv = 0;
                    for (int64_t n = 0; n < N; ++n) {
                        if (!tv_t[n]) {
                            n_to_v[n] = -1;
                            continue;
                        }
                        const int32_t slot = nv++;
                        n_to_v[n] = slot;
                        vx[slot] = tx_t[n];
                        vy[slot] = ty_t[n];
                        vh[slot] = th_t[n];
                        if (const_box) {
                            vsl[slot] = r_sl[n];
                            vsw[slot] = r_sw[n];
                            vshr[slot] = r_shr[n];
                            vrmax[slot] = r_rmax[n];
                        } else {
                            const int64_t idx = (n * R + r) * T + t;
                            const float l = len_3d ? len_p[idx] : len_p[n * R + r];
                            const float w = wid_3d ? wid_p[idx] : wid_p[n * R + r];
                            const float min_lw = (l < w) ? l : w;
                            const float shr = min_lw * crf_half;
                            const float sl = l - 2.0f * shr;
                            const float sw = w - 2.0f * shr;
                            vsl[slot] = sl;
                            vsw[slot] = sw;
                            vshr[slot] = shr;
                            vrmax[slot] = 0.5f * std::sqrt(sl * sl + sw * sw) + shr;
                        }
                        bcache[slot].ready = 0u;
                    }
                    wosac_nearest_solve_timestep(
                        E, RT, r * T + t, nv, ev_p, n_to_v.data(),
                        vx.data(), vy.data(), vh.data(),
                        vsl.data(), vsw.data(), vshr.data(), vrmax.data(),
                        bcache.data(), d2_buf.data(), cand_buf.data(), use_avx2, out_p, nullptr, use_avx512);
                }
            }
        });
    } else {
        // Low-rollout (R=1 det/ref): parallelize across (r, t) timesteps
        at::parallel_for(0, RT, 4, [&](int64_t rt0, int64_t rt1) {
            std::vector<int32_t> n_to_v(static_cast<size_t>(N));
            std::vector<float> vx(N_pad, 0.0f), vy(N_pad, 0.0f), vh(N_pad, 0.0f);
            std::vector<float> vsl(N_pad, 0.0f), vsw(N_pad, 0.0f), vshr(N_pad, 0.0f), vrmax(N_pad, 0.0f);
            std::vector<float> d2_buf(N_pad, 0.0f);
            std::vector<int32_t> cand_buf(static_cast<size_t>(N));
            std::vector<WosacBoxCache> bcache(static_cast<size_t>(N));

            for (int64_t rt = rt0; rt < rt1; ++rt) {
                const int64_t r = rt / T;
                const int64_t t = rt - r * T;
                int32_t nv = 0;
                for (int64_t n = 0; n < N; ++n) {
                    const int64_t off = (n * R + r) * T + t;
                    if (!v_p[off]) {
                        n_to_v[n] = -1;
                        continue;
                    }
                    const int32_t slot = nv++;
                    n_to_v[n] = slot;
                    vx[slot] = cx_p[off];
                    vy[slot] = cy_p[off];
                    vh[slot] = h_p[off];
                    if (const_box) {
                        const int64_t nr = n * R + r;
                        vsl[slot] = nr_sl[nr];
                        vsw[slot] = nr_sw[nr];
                        vshr[slot] = nr_shr[nr];
                        vrmax[slot] = nr_rmax[nr];
                    } else {
                        const float l = len_3d ? len_p[off] : len_p[n * R + r];
                        const float w = wid_3d ? wid_p[off] : wid_p[n * R + r];
                        const float min_lw = (l < w) ? l : w;
                        const float shr = min_lw * crf_half;
                        const float sl = l - 2.0f * shr;
                        const float sw = w - 2.0f * shr;
                        vsl[slot] = sl;
                        vsw[slot] = sw;
                        vshr[slot] = shr;
                        vrmax[slot] = 0.5f * std::sqrt(sl * sl + sw * sw) + shr;
                    }
                    bcache[slot].ready = 0u;
                }
                wosac_nearest_solve_timestep(
                    E, RT, rt, nv, ev_p, n_to_v.data(),
                    vx.data(), vy.data(), vh.data(),
                    vsl.data(), vsw.data(), vshr.data(), vrmax.data(),
                    bcache.data(), d2_buf.data(), cand_buf.data(), use_avx2, out_p, nullptr, use_avx512);
            }
        });
    }
    return out;
}

struct WosacTtcCand {
    float lb;
    float rotx;
    float abs_roty;
    float yd;
    int32_t k;
};

#if BBX_HAVE_X86_SIMD
BBX_TARGET_AVX2 static void wosac_ttc_speed_avx2(
        const float* __restrict__ sx,
        const float* __restrict__ sy,
        int64_t T_mid,
        float inv_dt,
        float* __restrict__ spd_out) {
    const __m256 vhalf = _mm256_set1_ps(0.5f);
    const __m256 vinv = _mm256_set1_ps(inv_dt);
    int64_t tm = 0;
    for (; tm + 8 <= T_mid; tm += 8) {
        const __m256 dx = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(sx + tm + 2), _mm256_loadu_ps(sx + tm)), vhalf);
        const __m256 dy = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(sy + tm + 2), _mm256_loadu_ps(sy + tm)), vhalf);
        const __m256 spd = _mm256_mul_ps(_mm256_sqrt_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy))), vinv);
        _mm256_storeu_ps(spd_out + tm, spd);
    }
    for (; tm < T_mid; ++tm) {
        const float dx = (sx[tm + 2] - sx[tm]) * 0.5f;
        const float dy = (sy[tm + 2] - sy[tm]) * 0.5f;
        spd_out[tm] = std::sqrt(dx * dx + dy * dy) * inv_dt;
    }
}

BBX_TARGET_AVX512 static int32_t wosac_ttc_filter_avx512(
        float ex, float ey, float eh, float ehl, float ehw, float cn, float sn,
        float max_hd, float max_ld_cap,
        const float* __restrict__ vx, const float* __restrict__ vy,
        const float* __restrict__ vh,
        const float* __restrict__ vhl, const float* __restrict__ vhw,
        int32_t nv, WosacTtcCand* __restrict__ cand_buf) {
    const __m512 vex = _mm512_set1_ps(ex);
    const __m512 vey = _mm512_set1_ps(ey);
    const __m512 veh = _mm512_set1_ps(eh);
    const __m512 vehl = _mm512_set1_ps(ehl);
    const __m512 vehw = _mm512_set1_ps(ehw);
    const __m512 vcn = _mm512_set1_ps(cn);
    const __m512 vsn = _mm512_set1_ps(sn);
    const __m512 vmax_hd = _mm512_set1_ps(max_hd);
    const __m512 vmax_ld = _mm512_set1_ps(max_ld_cap);
    const __m512i vabs_mask_i = _mm512_set1_epi32(0x7fffffff);
    const __m512 vzero = _mm512_setzero_ps();
    const __m512 vone = _mm512_set1_ps(1.0f);
    const __m512 veps = _mm512_set1_ps(1e-5f);
    int32_t nc = 0;
    for (int32_t k = 0; k < nv; k += 16) {
        const int rem = nv - k;
        const uint32_t valid_mask = (rem >= 16) ? 0xFFFFu : ((1u << rem) - 1u);
        const __m512 yd_raw = _mm512_sub_ps(_mm512_loadu_ps(vh + k), veh);
        const __m512 yd = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(yd_raw), vabs_mask_i));
        uint32_t m1 = static_cast<uint32_t>(_mm512_cmp_ps_mask(yd, vmax_hd, _CMP_LE_OQ)) & valid_mask;
        if (m1 == 0) continue;

        const __m512 rx = _mm512_sub_ps(_mm512_loadu_ps(vx + k), vex);
        const __m512 ry = _mm512_sub_ps(_mm512_loadu_ps(vy + k), vey);
        const __m512 rotx = _mm512_sub_ps(_mm512_mul_ps(vcn, rx), _mm512_mul_ps(vsn, ry));
        const __m512 rx_m_ehl = _mm512_sub_ps(rotx, vehl);
        uint32_t m2 = m1 & static_cast<uint32_t>(_mm512_cmp_ps_mask(rx_m_ehl, vzero, _CMP_GT_OQ));
        if (m2 == 0) continue;

        const __m512 roty = _mm512_add_ps(_mm512_mul_ps(vsn, rx), _mm512_mul_ps(vcn, ry));
        const __m512 abs_roty = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(roty), vabs_mask_i));
        const __m512 sy_ub = _mm512_min_ps(yd, vone);
        const __m512 hl_abs = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(vhl + k)), vabs_mask_i));
        const __m512 hw_abs = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(vhw + k)), vabs_mask_i));
        const __m512 lat_off_ub = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(hl_abs, sy_ub), hw_abs), veps);
        const __m512 lat_lb = _mm512_sub_ps(_mm512_sub_ps(abs_roty, vehw), lat_off_ub);
        uint32_t m3 = m2 & static_cast<uint32_t>(_mm512_cmp_ps_mask(lat_lb, vzero, _CMP_LT_OQ));
        if (m3 != 0) {
            const __m512 long_off_ub = _mm512_add_ps(_mm512_add_ps(hl_abs, _mm512_mul_ps(hw_abs, sy_ub)), veps);
            const __m512 vlb = _mm512_sub_ps(rx_m_ehl, long_off_ub);
            uint32_t mask = m3 & static_cast<uint32_t>(_mm512_cmp_ps_mask(vlb, vmax_ld, _CMP_LE_OQ));
            if (mask != 0) {
                alignas(64) float lb_a[16], rotx_a[16], arot_a[16], yd_a[16];
                _mm512_store_ps(lb_a, vlb);
                _mm512_store_ps(rotx_a, rotx);
                _mm512_store_ps(arot_a, abs_roty);
                _mm512_store_ps(yd_a, yd);
                while (mask != 0) {
                    const int lane = __builtin_ctz(mask);
                    mask &= mask - 1u;
                    cand_buf[nc++] = {lb_a[lane], rotx_a[lane], arot_a[lane], yd_a[lane], k + lane};
                }
            }
        }
    }
    return nc;
}

BBX_TARGET_AVX2 static int32_t wosac_ttc_filter_avx2(
        float ex, float ey, float eh, float ehl, float ehw, float cn, float sn,
        float max_hd, float max_ld_cap,
        const float* __restrict__ vx, const float* __restrict__ vy,
        const float* __restrict__ vh,
        const float* __restrict__ vhl, const float* __restrict__ vhw,
        int32_t nv, WosacTtcCand* __restrict__ cand_buf) {
    const __m256 vex = _mm256_set1_ps(ex);
    const __m256 vey = _mm256_set1_ps(ey);
    const __m256 veh = _mm256_set1_ps(eh);
    const __m256 vehl = _mm256_set1_ps(ehl);
    const __m256 vehw = _mm256_set1_ps(ehw);
    const __m256 vcn = _mm256_set1_ps(cn);
    const __m256 vsn = _mm256_set1_ps(sn);
    const __m256 vmax_hd = _mm256_set1_ps(max_hd);
    const __m256 vmax_ld = _mm256_set1_ps(max_ld_cap);
    const __m256 vabs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m256 veps = _mm256_set1_ps(1e-5f);
    int32_t nc = 0;
    for (int32_t k = 0; k < nv; k += 8) {
        const __m256 yd = _mm256_and_ps(_mm256_sub_ps(_mm256_loadu_ps(vh + k), veh), vabs_mask);
        const __m256 m1 = _mm256_cmp_ps(yd, vmax_hd, _CMP_LE_OQ);
        const int rem = nv - k;
        const int valid_mask = (rem >= 8) ? 0xFF : ((1 << rem) - 1);
        if ((_mm256_movemask_ps(m1) & valid_mask) == 0) continue;

        const __m256 rx = _mm256_sub_ps(_mm256_loadu_ps(vx + k), vex);
        const __m256 ry = _mm256_sub_ps(_mm256_loadu_ps(vy + k), vey);
        const __m256 rotx = _mm256_sub_ps(_mm256_mul_ps(vcn, rx), _mm256_mul_ps(vsn, ry));
        const __m256 rx_m_ehl = _mm256_sub_ps(rotx, vehl);
        const __m256 m2 = _mm256_and_ps(m1, _mm256_cmp_ps(rx_m_ehl, vzero, _CMP_GT_OQ));
        if ((_mm256_movemask_ps(m2) & valid_mask) == 0) continue;

        const __m256 roty = _mm256_add_ps(_mm256_mul_ps(vsn, rx), _mm256_mul_ps(vcn, ry));
        const __m256 abs_roty = _mm256_and_ps(roty, vabs_mask);
        const __m256 sy_ub = _mm256_min_ps(yd, vone);
        const __m256 hl_abs = _mm256_and_ps(_mm256_loadu_ps(vhl + k), vabs_mask);
        const __m256 hw_abs = _mm256_and_ps(_mm256_loadu_ps(vhw + k), vabs_mask);
        // Exact upper bound: |sin(yd)| <= min(yd, 1), |cos(yd)| <= 1
        const __m256 lat_off_ub = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(hl_abs, sy_ub), hw_abs), veps);
        const __m256 lat_lb = _mm256_sub_ps(_mm256_sub_ps(abs_roty, vehw), lat_off_ub);
        const __m256 m3 = _mm256_and_ps(m2, _mm256_cmp_ps(lat_lb, vzero, _CMP_LT_OQ));
        int mask = _mm256_movemask_ps(m3) & valid_mask;
        if (mask != 0) {
            const __m256 long_off_ub = _mm256_add_ps(_mm256_add_ps(hl_abs, _mm256_mul_ps(hw_abs, sy_ub)), veps);
            const __m256 vlb = _mm256_sub_ps(rx_m_ehl, long_off_ub);
            mask &= _mm256_movemask_ps(_mm256_cmp_ps(vlb, vmax_ld, _CMP_LE_OQ));
            if (mask != 0) {
                alignas(32) float lb_a[8], rotx_a[8], arot_a[8], yd_a[8];
                _mm256_store_ps(lb_a, vlb);
                _mm256_store_ps(rotx_a, rotx);
                _mm256_store_ps(arot_a, abs_roty);
                _mm256_store_ps(yd_a, yd);
                while (mask != 0) {
                    const int lane = __builtin_ctz(static_cast<unsigned int>(mask));
                    mask &= mask - 1;
                    cand_buf[nc++] = {lb_a[lane], rotx_a[lane], arot_a[lane], yd_a[lane], k + lane};
                }
            }
        }
    }
    return nc;
}
#endif

BBX_NO_FMA static inline float wosac_ttc_eval_ego(
        float ex, float ey, float eh, float espd, float ehl, float ehw, float spd0,
        const float* __restrict__ vx, const float* __restrict__ vy,
        const float* __restrict__ vh, const float* __restrict__ vspd,
        const float* __restrict__ vhl, const float* __restrict__ vhw,
        int32_t nv,
        float kMaxHeadingDiff, float kMaxHeadingDiffSmall, float kSmallOverlap, float kMaxTTC,
        bool use_avx2, WosacTtcCand* __restrict__ cand_buf, bool use_avx512 = false,
        const WosacBoxCache* cached_ego = nullptr) {
    // Exact early exit: every speed vspd[k] >= 0 (or NaN), so if !(espd > 0.0f) then
    // rel_spd = espd - best_spd <= 0.0f (or NaN) -> TTC is mathematically guaranteed kMaxTTC.
    if (!(espd > 0.0f)) return kMaxTTC;
    // Exact upper bound on longitudinal distance: since best_spd >= 0, rel_spd <= espd,
    // so any leader with long_dist > kMaxTTC * espd yields ttc > kMaxTTC (clamped to kMaxTTC).
    const float max_ld_cap = std::isfinite(espd)
        ? (kMaxTTC * espd * 1.001f + 1e-3f)
        : std::numeric_limits<float>::infinity();

    // IEEE-754 exact parity: cos(-h) == cos(h) and sin(-h) == -sin(h) (exact sign-bit flip)
    const float cn = (cached_ego && cached_ego->ready) ? cached_ego->c : std::cos(-eh);
    const float sn = (cached_ego && cached_ego->ready) ? (-cached_ego->s) : std::sin(-eh);
    int32_t nc = 0;
#if BBX_HAVE_X86_SIMD
    if (use_avx512) {
        nc = wosac_ttc_filter_avx512(
            ex, ey, eh, ehl, ehw, cn, sn, kMaxHeadingDiff, max_ld_cap,
            vx, vy, vh, vhl, vhw, nv, cand_buf);
    } else if (use_avx2) {
        nc = wosac_ttc_filter_avx2(
            ex, ey, eh, ehl, ehw, cn, sn, kMaxHeadingDiff, max_ld_cap,
            vx, vy, vh, vhl, vhw, nv, cand_buf);
    } else
#else
    (void)use_avx2;
    (void)use_avx512;
#endif
    {
        for (int32_t k = 0; k < nv; ++k) {
            const float yd = std::fabs(vh[k] - eh);
            if (!(yd <= kMaxHeadingDiff)) continue;
            const float rx = vx[k] - ex;
            const float ry = vy[k] - ey;
            const float rotx = cn * rx - sn * ry;
            const float rx_m_ehl = rotx - ehl;
            if (!(rx_m_ehl > 0.0f)) continue;
            const float roty = sn * rx + cn * ry;
            const float abs_roty = std::fabs(roty);
            const float sy_ub = (yd < 1.0f) ? yd : 1.0f;
            const float hl_abs = std::fabs(vhl[k]);
            const float hw_abs = std::fabs(vhw[k]);
            const float lat_off_ub = hl_abs * sy_ub + hw_abs + 1e-5f;
            if (!(abs_roty - ehw - lat_off_ub < 0.0f)) continue;
            const float lb = rx_m_ehl - (hl_abs + hw_abs * sy_ub + 1e-5f);
            if (!(lb <= max_ld_cap)) continue;
            cand_buf[nc++] = {lb, rotx, abs_roty, yd, k};
        }
    }

    // Insertion-sort tiny survivor list (typically 0..4 items) by lower-bound longitudinal distance
    for (int32_t i = 1; i < nc; ++i) {
        const WosacTtcCand cur = cand_buf[i];
        int32_t j = i - 1;
        while (j >= 0 && cand_buf[j].lb > cur.lb) {
            cand_buf[j + 1] = cand_buf[j];
            --j;
        }
        cand_buf[j + 1] = cur;
    }

    float best_ld = 1e10f;
    float best_spd = spd0;
    int32_t best_k = std::numeric_limits<int32_t>::max();
    for (int32_t ci = 0; ci < nc; ++ci) {
        const WosacTtcCand& c = cand_buf[ci];
        if (c.lb > best_ld) break;
        const int32_t k = c.k;
        const float ac = std::fabs(std::cos(c.yd));
        const float as = std::fabs(std::sin(c.yd));
        const float long_dist = c.rotx - ehl - (vhl[k] * ac + vhw[k] * as);
        if (!(long_dist > 0.0f)) continue;
        const float lat_ov = c.abs_roty - ehw - (vhl[k] * as + vhw[k] * ac);
        if (!(lat_ov < 0.0f)) continue;
        if (!(lat_ov < -kSmallOverlap || c.yd <= kMaxHeadingDiffSmall)) continue;
        if (long_dist < best_ld || (long_dist == best_ld && k < best_k)) {
            best_ld = long_dist;
            best_spd = vspd[k];
            best_k = k;
        }
    }
    const float rel_spd = espd - best_spd;
    if (rel_spd > 0.0f) {
        const float ttc = best_ld / rel_spd;
        return (ttc < kMaxTTC) ? ttc : kMaxTTC;
    }
    return kMaxTTC;
}

BBX_NO_FMA torch::Tensor wosac_time_to_collision_cpu(
        torch::Tensor center_x,
        torch::Tensor center_y,
        torch::Tensor length,
        torch::Tensor width,
        torch::Tensor heading,
        torch::Tensor valid,
        torch::Tensor eval_indices,
        double seconds_per_step) {
    TORCH_CHECK(center_x.device().is_cpu() && center_y.device().is_cpu() &&
                length.device().is_cpu() && width.device().is_cpu() &&
                heading.device().is_cpu() && valid.device().is_cpu() &&
                eval_indices.device().is_cpu(),
                "wosac_time_to_collision_cpu expects CPU tensors");
    TORCH_CHECK(center_x.dim() == 3 && center_y.sizes() == center_x.sizes() &&
                heading.sizes() == center_x.sizes() && valid.sizes() == center_x.sizes(),
                "wosac_time_to_collision_cpu expects 3D (N, R, T) tensors");
    TORCH_CHECK(eval_indices.dim() == 1,
                "wosac_time_to_collision_cpu expects 1D eval_indices");
    TORCH_CHECK(center_x.scalar_type() == torch::kFloat32 && center_y.scalar_type() == torch::kFloat32 &&
                length.scalar_type() == torch::kFloat32 && width.scalar_type() == torch::kFloat32 &&
                heading.scalar_type() == torch::kFloat32,
                "wosac_time_to_collision_cpu expects float32 tensors");
    auto cx_c = center_x.contiguous();
    auto cy_c = center_y.contiguous();
    auto h_c = heading.contiguous();
    auto v_c = valid.to(torch::kBool).contiguous();
    auto ev_c = eval_indices.to(torch::kInt64).contiguous();
    auto len_c = length.contiguous();
    auto wid_c = width.contiguous();

    const int64_t N = cx_c.size(0);
    const int64_t R = cx_c.size(1);
    const int64_t T = cx_c.size(2);
    const int64_t E = ev_c.size(0);
    auto valid_box_dim_shape = [&](const torch::Tensor& t) {
        if (t.dim() == 2) return t.size(0) == N && t.size(1) == R;
        if (t.dim() == 3) return t.size(0) == N && t.size(1) == R && (t.size(2) == T || t.size(2) == 1);
        return false;
    };
    TORCH_CHECK(valid_box_dim_shape(len_c) && valid_box_dim_shape(wid_c),
                "wosac_time_to_collision_cpu expects length/width of shape (N, R), (N, R, 1), or (N, R, T)");
    const int64_t* ev_chk = ev_c.data_ptr<int64_t>();
    for (int64_t e = 0; e < E; ++e) {
        TORCH_CHECK(ev_chk[e] >= 0 && ev_chk[e] < N,
                    "eval_indices out of range: ", ev_chk[e], " for N=", N);
    }

    constexpr float kMaxTTC = 5.0f;
    auto out = torch::full({E, R, T}, kMaxTTC, torch::TensorOptions().dtype(torch::kFloat32));
    if (E == 0 || N == 0 || R == 0 || T <= 2) return out;

    const bool len_3d = (len_c.dim() == 3 && len_c.size(2) == T && T > 1);
    const bool wid_3d = (wid_c.dim() == 3 && wid_c.size(2) == T && T > 1);
    const float inv_dt = static_cast<float>(1.0 / seconds_per_step);
    const float kMaxHeadingDiff = static_cast<float>(75.0 * M_PI / 180.0);
    const float kMaxHeadingDiffSmall = static_cast<float>(10.0 * M_PI / 180.0);
    constexpr float kSmallOverlap = 0.5f;

    const float* cx_p = cx_c.data_ptr<float>();
    const float* cy_p = cy_c.data_ptr<float>();
    const float* len_p = len_c.data_ptr<float>();
    const float* wid_p = wid_c.data_ptr<float>();
    const float* h_p = h_c.data_ptr<float>();
    const bool* v_p = v_c.data_ptr<bool>();
    const int64_t* ev_p = ev_c.data_ptr<int64_t>();
    float* out_p = out.data_ptr<float>();

    const int64_t RT = R * T;
    const int64_t T_mid = T - 2;
    const bool const_box = (!len_3d && !wid_3d);
    const bool use_avx512 = bbx_cpu_has_avx512f_avx2();
    const bool use_avx2 = bbx_cpu_has_avx2();
    const size_t N_pad = static_cast<size_t>(N) + 16;

    if (R >= 4) {
        // Parallelize over rollouts r = 0..R-1 with L2-resident (T_mid, N) transpose per rollout
        at::parallel_for(0, R, 1, [&](int64_t r0, int64_t r1) {
            const size_t TMN = static_cast<size_t>(T_mid * N);
            std::vector<float> tx(TMN), ty(TMN), th(TMN), tspd(TMN);
            std::vector<uint8_t> tv(TMN);
            std::vector<float> spd_row(static_cast<size_t>(T_mid));
            std::vector<float> r_hl(static_cast<size_t>(N)), r_hw(static_cast<size_t>(N));
            std::vector<float> vx(N_pad, 0.0f), vy(N_pad, 0.0f);
            std::vector<float> vhl(N_pad, 0.0f), vhw(N_pad, 0.0f);
            std::vector<float> vh(N_pad, 0.0f), vspd(N_pad, 0.0f);
            std::vector<WosacTtcCand> cand_buf(static_cast<size_t>(N));

            for (int64_t r = r0; r < r1; ++r) {
                for (int64_t n = 0; n < N; ++n) {
                    const int64_t src_off = (n * R + r) * T;
                    const float* sx = cx_p + src_off;
                    const float* sy = cy_p + src_off;
                    const float* sh = h_p + src_off;
                    const bool* sv = v_p + src_off;
#if BBX_HAVE_X86_SIMD
                    if (use_avx2) {
                        wosac_ttc_speed_avx2(sx, sy, T_mid, inv_dt, spd_row.data());
                    } else
#endif
                    {
                        for (int64_t tm = 0; tm < T_mid; ++tm) {
                            const float dx = (sx[tm + 2] - sx[tm]) * 0.5f;
                            const float dy = (sy[tm + 2] - sy[tm]) * 0.5f;
                            spd_row[tm] = std::sqrt(dx * dx + dy * dy) * inv_dt;
                        }
                    }
                    for (int64_t tm = 0; tm < T_mid; ++tm) {
                        const int64_t t = tm + 1;
                        const size_t dst = static_cast<size_t>(tm * N + n);
                        tx[dst] = sx[t];
                        ty[dst] = sy[t];
                        th[dst] = sh[t];
                        tv[dst] = sv[t] ? 1u : 0u;
                        tspd[dst] = spd_row[tm];
                    }
                    if (const_box) {
                        r_hl[n] = len_p[n * R + r] * 0.5f;
                        r_hw[n] = wid_p[n * R + r] * 0.5f;
                    }
                }

                for (int64_t tm = 0; tm < T_mid; ++tm) {
                    const int64_t t = tm + 1;
                    const int64_t rt = r * T + t;
                    const size_t base = static_cast<size_t>(tm * N);
                    const float* tx_t = tx.data() + base;
                    const float* ty_t = ty.data() + base;
                    const float* th_t = th.data() + base;
                    const float* tspd_t = tspd.data() + base;
                    const uint8_t* tv_t = tv.data() + base;

                    const float spd0 = tspd_t[0];
                    int32_t nv = 0;
                    for (int64_t n = 0; n < N; ++n) {
                        if (!tv_t[n]) continue;
                        const int32_t slot = nv++;
                        vx[slot] = tx_t[n];
                        vy[slot] = ty_t[n];
                        vh[slot] = th_t[n];
                        vspd[slot] = tspd_t[n];
                        if (const_box) {
                            vhl[slot] = r_hl[n];
                            vhw[slot] = r_hw[n];
                        } else {
                            const int64_t off = (n * R + r) * T + t;
                            vhl[slot] = (len_3d ? len_p[off] : len_p[n * R + r]) * 0.5f;
                            vhw[slot] = (wid_3d ? wid_p[off] : wid_p[n * R + r]) * 0.5f;
                        }
                    }

                    for (int64_t e = 0; e < E; ++e) {
                        const int64_t orig_e = ev_p[e];
                        float ehl, ehw;
                        if (const_box) {
                            ehl = r_hl[orig_e]; ehw = r_hw[orig_e];
                        } else {
                            const int64_t eoff = (orig_e * R + r) * T + t;
                            ehl = (len_3d ? len_p[eoff] : len_p[orig_e * R + r]) * 0.5f;
                            ehw = (wid_3d ? wid_p[eoff] : wid_p[orig_e * R + r]) * 0.5f;
                        }
                        out_p[e * RT + rt] = wosac_ttc_eval_ego(
                            tx_t[orig_e], ty_t[orig_e], th_t[orig_e], tspd_t[orig_e],
                            ehl, ehw, spd0,
                            vx.data(), vy.data(), vh.data(), vspd.data(),
                            vhl.data(), vhw.data(), nv,
                            kMaxHeadingDiff, kMaxHeadingDiffSmall, kSmallOverlap, kMaxTTC,
                            use_avx2, cand_buf.data(), use_avx512);
                    }
                }
            }
        });
    } else {
        // Low-rollout (R=1 det/ref): parallelize across (r, tm) timesteps
        const int64_t RTM = R * T_mid;
        at::parallel_for(0, RTM, 4, [&](int64_t rtm0, int64_t rtm1) {
            std::vector<float> tx_t(static_cast<size_t>(N)), ty_t(static_cast<size_t>(N));
            std::vector<float> th_t(static_cast<size_t>(N)), tspd_t(static_cast<size_t>(N));
            std::vector<float> vx(N_pad, 0.0f), vy(N_pad, 0.0f);
            std::vector<float> vhl(N_pad, 0.0f), vhw(N_pad, 0.0f);
            std::vector<float> vh(N_pad, 0.0f), vspd(N_pad, 0.0f);
            std::vector<WosacTtcCand> cand_buf(static_cast<size_t>(N));

            for (int64_t rtm = rtm0; rtm < rtm1; ++rtm) {
                const int64_t r = rtm / T_mid;
                const int64_t tm = rtm - r * T_mid;
                const int64_t t = tm + 1;
                const int64_t rt = r * T + t;

                int32_t nv = 0;
                for (int64_t n = 0; n < N; ++n) {
                    const int64_t base = (n * R + r) * T;
                    const int64_t off = base + t;
                    const float x = cx_p[off];
                    const float y = cy_p[off];
                    const float h = h_p[off];
                    const float dx = (cx_p[off + 1] - cx_p[off - 1]) * 0.5f;
                    const float dy = (cy_p[off + 1] - cy_p[off - 1]) * 0.5f;
                    const float spd = std::sqrt(dx * dx + dy * dy) * inv_dt;
                    tx_t[n] = x; ty_t[n] = y; th_t[n] = h; tspd_t[n] = spd;
                    if (!v_p[off]) continue;
                    const int32_t slot = nv++;
                    vx[slot] = x; vy[slot] = y; vh[slot] = h; vspd[slot] = spd;
                    vhl[slot] = (len_3d ? len_p[off] : len_p[n * R + r]) * 0.5f;
                    vhw[slot] = (wid_3d ? wid_p[off] : wid_p[n * R + r]) * 0.5f;
                }
                const float spd0 = tspd_t[0];
                for (int64_t e = 0; e < E; ++e) {
                    const int64_t orig_e = ev_p[e];
                    const int64_t eoff = (orig_e * R + r) * T + t;
                    const float ehl = (len_3d ? len_p[eoff] : len_p[orig_e * R + r]) * 0.5f;
                    const float ehw = (wid_3d ? wid_p[eoff] : wid_p[orig_e * R + r]) * 0.5f;
                    out_p[e * RT + rt] = wosac_ttc_eval_ego(
                        tx_t[orig_e], ty_t[orig_e], th_t[orig_e], tspd_t[orig_e],
                        ehl, ehw, spd0,
                        vx.data(), vy.data(), vh.data(), vspd.data(),
                        vhl.data(), vhw.data(), nv,
                        kMaxHeadingDiff, kMaxHeadingDiffSmall, kSmallOverlap, kMaxTTC,
                        use_avx2, cand_buf.data(), use_avx512);
                }
            }
        });
    }
    return out;
}

// Exact 2D spatial hash grid for large-scenario WOSAC interaction (nv > 128).
// Guarantees 0-ULP bit-exact parity with full O(N^2) scan while turning O(N^2) into O(N),
// including exact prototype deduplication for dense pileup cells (e.g., GOAL_REMOVE at (-10000, -10000)).
struct WosacSpatialGrid {
    static constexpr int32_t kDenseCellThreshold = 64;

    struct DenseProto {
        int32_t rep_k;
        int32_t count;
        uint32_t bx, by, bh, bsl, bsw, bshr;
        uint8_t finite_h;
    };
    struct DenseTtcProto {
        int32_t min_k;
        uint32_t bx, by, bh, bhl, bhw, bspd;
        uint8_t mergeable;
    };
    struct DenseCell {
        int32_t cx, cy;
        int32_t proto_start, proto_end;
        int32_t ttc_start, ttc_end;
    };

    std::vector<int32_t> head;
    std::vector<int32_t> next;
    std::vector<int32_t> bucket_cnt;
    std::vector<int32_t> used_buckets;
    std::vector<int32_t> dense_buckets;
    std::vector<int32_t> cell_x;
    std::vector<int32_t> cell_y;
    std::vector<int32_t> nan_list;

    // Dense-cell tables (unused when every bucket has <= kDenseCellThreshold agents)
    std::vector<DenseCell> dense_cells;
    std::vector<DenseProto> dense_protos;
    std::vector<DenseTtcProto> dense_ttc_protos;
    // Contiguous SoA mirrors for AVX-512 / AVX2 SIMD dense-cell scans (padded by 16)
    std::vector<float> dp_x, dp_y, dp_rmax;
    std::vector<int32_t> dp_rep_k, dp_count;
    std::vector<float> dtp_x, dtp_y, dtp_h, dtp_hl, dtp_hw;
    std::vector<int32_t> dtp_min_k;
    std::vector<int32_t> dense_head;
    std::vector<int32_t> dense_next;
    std::vector<int32_t> agent_dense_proto;
    mutable std::vector<float> proto_sd_val;
    mutable std::vector<uint8_t> proto_sd_ready;
    std::vector<int32_t> scratch_bucket_k;
    std::vector<int32_t> scratch_ht;
    bool has_dense = false;

    int32_t mask = 0;
    float cell_size = 16.0f;
    double inv_cell = 1.0 / 16.0;
    float max_rmax = 0.0f;
    float max_hl_hw = 0.0f;

    static inline uint32_t hash_cell(int32_t cx, int32_t cy) {
        const uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(cx)) * 73856093ULL) ^
                           (static_cast<uint64_t>(static_cast<uint32_t>(cy)) * 19349663ULL);
        return static_cast<uint32_t>(h ^ (h >> 32));
    }

    static inline uint32_t fbits(float f) {
        uint32_t u = 0;
        std::memcpy(&u, &f, sizeof(uint32_t));
        return u;
    }

    static inline uint32_t hash6(uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t e, uint32_t f) {
        uint64_t h = (static_cast<uint64_t>(a) * 0x9e3779b185ebca87ULL) ^
                     (static_cast<uint64_t>(b) * 0xc2b2ae3d27d4eb4fULL) ^
                     (static_cast<uint64_t>(c) * 0x165667b19e3779f9ULL) ^
                     (static_cast<uint64_t>(d) * 0x85ebca77c2b2ae63ULL) ^
                     (static_cast<uint64_t>(e) * 0x27d4eb2f165667c5ULL) ^
                     (static_cast<uint64_t>(f) * 0x94d049bb133111ebULL);
        h ^= (h >> 33);
        h *= 0xff51afd7ed558ccdULL;
        h ^= (h >> 33);
        return static_cast<uint32_t>(h);
    }

    inline int32_t find_dense_cell(int32_t qx, int32_t qy) const {
        if (!has_dense) return -1;
        int32_t di = dense_head[hash_cell(qx, qy) & static_cast<uint32_t>(mask)];
        while (di >= 0) {
            const DenseCell& dc = dense_cells[static_cast<size_t>(di)];
            if (dc.cx == qx && dc.cy == qy) return di;
            di = dense_next[static_cast<size_t>(di)];
        }
        return -1;
    }

    BBX_NO_FMA void build(
            const float* __restrict__ vx, const float* __restrict__ vy,
            const float* __restrict__ vh,
            const float* __restrict__ vsl, const float* __restrict__ vsw, const float* __restrict__ vshr,
            const float* __restrict__ vrmax,
            const float* __restrict__ vhl, const float* __restrict__ vhw,
            const float* __restrict__ vspd,
            int32_t nv, bool need_hl_hw) {
        nan_list.clear();
        has_dense = false;
        dense_cells.clear();
        dense_protos.clear();
        dense_ttc_protos.clear();
        dp_x.clear(); dp_y.clear(); dp_rmax.clear(); dp_rep_k.clear(); dp_count.clear();
        dtp_x.clear(); dtp_y.clear(); dtp_h.clear(); dtp_hl.clear(); dtp_hw.clear(); dtp_min_k.clear();
        dense_next.clear();

        auto is_grid_valid = [&](int32_t k) -> bool {
            if (!std::isfinite(vx[k]) || !std::isfinite(vy[k]) || !std::isfinite(vrmax[k])) return false;
            if (need_hl_hw && (!std::isfinite(vhl[k]) || !std::isfinite(vhw[k]))) return false;
            return true;
        };

        float mr = 0.0f;
        float mhw = 0.0f;
        for (int32_t k = 0; k < nv; ++k) {
            if (!is_grid_valid(k)) {
                nan_list.push_back(k);
                continue;
            }
            const float r = vrmax[k];
            if (r > mr) mr = r;
            if (need_hl_hw) {
                const float sum_hh = std::fabs(vhl[k]) + std::fabs(vhw[k]);
                if (sum_hh > mhw) mhw = sum_hh;
            }
        }
        max_rmax = mr;
        max_hl_hw = mhw;
        cell_size = std::max(16.0f, 2.0f * mr);
        inv_cell = 1.0 / static_cast<double>(cell_size);

        int32_t cap = 256;
        const int32_t target = nv * 2;
        while (cap < target && cap < (1 << 22)) cap <<= 1;
        if (static_cast<int32_t>(head.size()) != cap) {
            head.assign(static_cast<size_t>(cap), -1);
            bucket_cnt.assign(static_cast<size_t>(cap), 0);
            dense_head.assign(static_cast<size_t>(cap), -1);
            used_buckets.clear();
            dense_buckets.clear();
        } else {
            for (int32_t b : used_buckets) {
                head[static_cast<size_t>(b)] = -1;
                bucket_cnt[static_cast<size_t>(b)] = 0;
            }
            used_buckets.clear();
            for (int32_t b : dense_buckets) {
                dense_head[static_cast<size_t>(b)] = -1;
            }
            dense_buckets.clear();
        }
        mask = cap - 1;
        next.resize(static_cast<size_t>(nv));
        cell_x.resize(static_cast<size_t>(nv));
        cell_y.resize(static_cast<size_t>(nv));

        for (int32_t k = 0; k < nv; ++k) {
            if (!is_grid_valid(k)) continue;
            const double gx_d = std::floor(static_cast<double>(vx[k]) * static_cast<double>(inv_cell));
            const double gy_d = std::floor(static_cast<double>(vy[k]) * static_cast<double>(inv_cell));
            if (!(gx_d > -2.0e9 && gx_d < 2.0e9 && gy_d > -2.0e9 && gy_d < 2.0e9)) {
                nan_list.push_back(k);
                continue;
            }
            const int32_t cx = static_cast<int32_t>(gx_d);
            const int32_t cy = static_cast<int32_t>(gy_d);
            cell_x[static_cast<size_t>(k)] = cx;
            cell_y[static_cast<size_t>(k)] = cy;
            const uint32_t b = hash_cell(cx, cy) & static_cast<uint32_t>(mask);
            const int32_t prev_cnt = bucket_cnt[b];
            if (prev_cnt == 0) {
                used_buckets.push_back(static_cast<int32_t>(b));
            }
            next[static_cast<size_t>(k)] = head[b];
            head[b] = k;
            if (prev_cnt == kDenseCellThreshold) {
                dense_buckets.push_back(static_cast<int32_t>(b));
            }
            bucket_cnt[b] = prev_cnt + 1;
        }

        if (dense_buckets.empty()) return;

        if (static_cast<int32_t>(dense_head.size()) != cap) {
            dense_head.assign(static_cast<size_t>(cap), -1);
        }
        agent_dense_proto.assign(static_cast<size_t>(nv), -1);

        for (int32_t b : dense_buckets) {
            scratch_bucket_k.clear();
            int32_t first_k = head[static_cast<size_t>(b)];
            const int32_t cx0 = (first_k >= 0) ? cell_x[static_cast<size_t>(first_k)] : 0;
            const int32_t cy0 = (first_k >= 0) ? cell_y[static_cast<size_t>(first_k)] : 0;
            bool same_cell = true;
            for (int32_t k = first_k; k >= 0; k = next[static_cast<size_t>(k)]) {
                scratch_bucket_k.push_back(k);
                if (cell_x[static_cast<size_t>(k)] != cx0 || cell_y[static_cast<size_t>(k)] != cy0) {
                    same_cell = false;
                }
            }
            // Fast O(N) path when bucket has no hash collision (linked list is strictly descending in k)
            if (same_cell) {
                std::reverse(scratch_bucket_k.begin(), scratch_bucket_k.end());
            } else {
                std::sort(scratch_bucket_k.begin(), scratch_bucket_k.end(), [&](int32_t a, int32_t c) {
                    if (cell_x[static_cast<size_t>(a)] != cell_x[static_cast<size_t>(c)]) {
                        return cell_x[static_cast<size_t>(a)] < cell_x[static_cast<size_t>(c)];
                    }
                    if (cell_y[static_cast<size_t>(a)] != cell_y[static_cast<size_t>(c)]) {
                        return cell_y[static_cast<size_t>(a)] < cell_y[static_cast<size_t>(c)];
                    }
                    return a < c;
                });
            }

            const int32_t bn = static_cast<int32_t>(scratch_bucket_k.size());
            int32_t pos = 0;
            while (pos < bn) {
                const int32_t cx = cell_x[static_cast<size_t>(scratch_bucket_k[static_cast<size_t>(pos)])];
                const int32_t cy = cell_y[static_cast<size_t>(scratch_bucket_k[static_cast<size_t>(pos)])];
                int32_t end_pos = pos + 1;
                while (end_pos < bn &&
                       cell_x[static_cast<size_t>(scratch_bucket_k[static_cast<size_t>(end_pos)])] == cx &&
                       cell_y[static_cast<size_t>(scratch_bucket_k[static_cast<size_t>(end_pos)])] == cy) {
                    ++end_pos;
                }
                const int32_t cell_cnt = end_pos - pos;
                if (cell_cnt <= kDenseCellThreshold) {
                    pos = end_pos;
                    continue;
                }

                has_dense = true;
                int32_t ht_cap = 256;
                while (ht_cap < cell_cnt * 2) ht_cap <<= 1;
                const uint32_t ht_mask = static_cast<uint32_t>(ht_cap - 1);
                scratch_ht.assign(static_cast<size_t>(ht_cap), -1);

                const int32_t proto_start = static_cast<int32_t>(dense_protos.size());
                for (int32_t idx = pos; idx < end_pos; ++idx) {
                    const int32_t k = scratch_bucket_k[static_cast<size_t>(idx)];
                    const uint32_t bx = fbits(vx[k]);
                    const uint32_t by = fbits(vy[k]);
                    const uint32_t bh = fbits(vh[k]);
                    const uint32_t bsl = fbits(vsl[k]);
                    const uint32_t bsw = fbits(vsw[k]);
                    const uint32_t bshr = fbits(vshr[k]);
                    const uint8_t fin_h = std::isfinite(vh[k]) ? 1u : 0u;
                    if (!fin_h) {
                        const int32_t pid = static_cast<int32_t>(dense_protos.size());
                        dense_protos.push_back({k, 1, bx, by, bh, bsl, bsw, bshr, 0u});
                        dp_x.push_back(vx[k]); dp_y.push_back(vy[k]); dp_rmax.push_back(vrmax[k]);
                        dp_rep_k.push_back(k); dp_count.push_back(1);
                        agent_dense_proto[static_cast<size_t>(k)] = pid;
                        continue;
                    }
                    uint32_t slot = hash6(bx, by, bh, bsl, bsw, bshr) & ht_mask;
                    int32_t found_pid = -1;
                    while (true) {
                        const int32_t pid = scratch_ht[slot];
                        if (pid < 0) break;
                        const DenseProto& dp = dense_protos[static_cast<size_t>(pid)];
                        if (dp.bx == bx && dp.by == by && dp.bh == bh &&
                            dp.bsl == bsl && dp.bsw == bsw && dp.bshr == bshr) {
                            found_pid = pid;
                            break;
                        }
                        slot = (slot + 1u) & ht_mask;
                    }
                    if (found_pid >= 0) {
                        dense_protos[static_cast<size_t>(found_pid)].count++;
                        dp_count[static_cast<size_t>(found_pid)]++;
                        agent_dense_proto[static_cast<size_t>(k)] = found_pid;
                    } else {
                        const int32_t pid = static_cast<int32_t>(dense_protos.size());
                        dense_protos.push_back({k, 1, bx, by, bh, bsl, bsw, bshr, 1u});
                        dp_x.push_back(vx[k]); dp_y.push_back(vy[k]); dp_rmax.push_back(vrmax[k]);
                        dp_rep_k.push_back(k); dp_count.push_back(1);
                        scratch_ht[slot] = pid;
                        agent_dense_proto[static_cast<size_t>(k)] = pid;
                    }
                }
                const int32_t proto_end = static_cast<int32_t>(dense_protos.size());
                const int32_t n_unique_sd = proto_end - proto_start;

                int32_t ttc_start = static_cast<int32_t>(dtp_min_k.size());
                int32_t ttc_end = ttc_start;
                if (need_hl_hw && vspd != nullptr) {
                    if (n_unique_sd * 8 > cell_cnt * 7) {
                        // Almost every agent is distinct (e.g. stochastic rollouts): pack raw
                        // cell directly into contiguous SoA for AVX-512 TTC filter (skip 2nd hash table)
                        for (int32_t idx = pos; idx < end_pos; ++idx) {
                            const int32_t k = scratch_bucket_k[static_cast<size_t>(idx)];
                            dtp_x.push_back(vx[k]);
                            dtp_y.push_back(vy[k]);
                            dtp_h.push_back(vh[k]);
                            dtp_hl.push_back(vhl[k]);
                            dtp_hw.push_back(vhw[k]);
                            dtp_min_k.push_back(k);
                        }
                        ttc_end = static_cast<int32_t>(dtp_min_k.size());
                    } else {
                        const int32_t ttc_proto_base = static_cast<int32_t>(dense_ttc_protos.size());
                        scratch_ht.assign(static_cast<size_t>(ht_cap), -1);
                        for (int32_t idx = pos; idx < end_pos; ++idx) {
                            const int32_t k = scratch_bucket_k[static_cast<size_t>(idx)];
                            const uint32_t bx = fbits(vx[k]);
                            const uint32_t by = fbits(vy[k]);
                            const uint32_t bh = fbits(vh[k]);
                            const uint32_t bhl = fbits(vhl[k]);
                            const uint32_t bhw = fbits(vhw[k]);
                            const uint32_t bspd = fbits(vspd[k]);
                            const uint8_t ok_m = (std::isfinite(vh[k]) && std::isfinite(vspd[k])) ? 1u : 0u;
                            if (!ok_m) {
                                dense_ttc_protos.push_back({k, bx, by, bh, bhl, bhw, bspd, 0u});
                                continue;
                            }
                            uint32_t slot = hash6(bx, by, bh, bhl, bhw, bspd) & ht_mask;
                            int32_t found_tid = -1;
                            while (true) {
                                const int32_t tid = scratch_ht[slot];
                                if (tid < 0) break;
                                const DenseTtcProto& tp = dense_ttc_protos[static_cast<size_t>(tid)];
                                if (tp.bx == bx && tp.by == by && tp.bh == bh &&
                                    tp.bhl == bhl && tp.bhw == bhw && tp.bspd == bspd) {
                                    found_tid = tid;
                                    break;
                                }
                                slot = (slot + 1u) & ht_mask;
                            }
                            if (found_tid >= 0) {
                                if (k < dense_ttc_protos[static_cast<size_t>(found_tid)].min_k) {
                                    dense_ttc_protos[static_cast<size_t>(found_tid)].min_k = k;
                                }
                            } else {
                                const int32_t tid = static_cast<int32_t>(dense_ttc_protos.size());
                                dense_ttc_protos.push_back({k, bx, by, bh, bhl, bhw, bspd, 1u});
                                scratch_ht[slot] = tid;
                            }
                        }
                        const int32_t ttc_proto_end = static_cast<int32_t>(dense_ttc_protos.size());
                        for (int32_t ti = ttc_proto_base; ti < ttc_proto_end; ++ti) {
                            const int32_t k = dense_ttc_protos[static_cast<size_t>(ti)].min_k;
                            dtp_x.push_back(vx[k]);
                            dtp_y.push_back(vy[k]);
                            dtp_h.push_back(vh[k]);
                            dtp_hl.push_back(vhl[k]);
                            dtp_hw.push_back(vhw[k]);
                            dtp_min_k.push_back(k);
                        }
                        ttc_end = static_cast<int32_t>(dtp_min_k.size());
                    }
                }

                const int32_t dc_idx = static_cast<int32_t>(dense_cells.size());
                dense_cells.push_back({cx, cy, proto_start, proto_end, ttc_start, ttc_end});
                dense_next.push_back(dense_head[static_cast<size_t>(b)]);
                dense_head[static_cast<size_t>(b)] = dc_idx;

                pos = end_pos;
            }
        }

        if (has_dense) {
            // Pad SoA vectors by 16 floats for safe unmasked AVX-512 tail loads
            const size_t n_dp = dp_x.size();
            dp_x.resize(n_dp + 16u, 0.0f);
            dp_y.resize(n_dp + 16u, 0.0f);
            dp_rmax.resize(n_dp + 16u, 0.0f);
            const size_t n_dtp = dtp_x.size();
            if (n_dtp > 0) {
                dtp_x.resize(n_dtp + 16u, 0.0f);
                dtp_y.resize(n_dtp + 16u, 0.0f);
                dtp_h.resize(n_dtp + 16u, 0.0f);
                dtp_hl.resize(n_dtp + 16u, 0.0f);
                dtp_hw.resize(n_dtp + 16u, 0.0f);
            }
            proto_sd_val.resize(dense_protos.size());
            proto_sd_ready.assign(dense_protos.size(), 0u);
        }
    }
};

#if BBX_HAVE_X86_SIMD
BBX_TARGET_AVX512 static int32_t wosac_dense_seed_d2_avx512(
        float ex, float ey,
        const float* __restrict__ px, const float* __restrict__ py,
        const int32_t* __restrict__ rep_k, const int32_t* __restrict__ cnt,
        int32_t se, int32_t n, float* __restrict__ d2_out) {
    const __m512 vex = _mm512_set1_ps(ex);
    const __m512 vey = _mm512_set1_ps(ey);
    float best_d2 = std::numeric_limits<float>::infinity();
    int32_t best_i = -1;
    __m512 vbest = _mm512_set1_ps(best_d2);
    for (int32_t i = 0; i < n; i += 16) {
        const __m512 dx = _mm512_sub_ps(vex, _mm512_loadu_ps(px + i));
        const __m512 dy = _mm512_sub_ps(vey, _mm512_loadu_ps(py + i));
        const __m512 d2 = _mm512_add_ps(_mm512_mul_ps(dx, dx), _mm512_mul_ps(dy, dy));
        _mm512_storeu_ps(d2_out + i, d2);
        const int rem = n - i;
        const uint32_t vmask = (rem >= 16) ? 0xFFFFu : ((1u << rem) - 1u);
        uint32_t m = static_cast<uint32_t>(_mm512_cmp_ps_mask(d2, vbest, _CMP_LT_OQ)) & vmask;
        if (m != 0) {
            while (m != 0) {
                const int lane = __builtin_ctz(m);
                m &= m - 1u;
                const int32_t idx = i + lane;
                if (cnt[idx] == 1 && rep_k[idx] == se) continue;
                const float v = d2_out[idx];
                if (v < best_d2) {
                    best_d2 = v;
                    best_i = idx;
                }
            }
            vbest = _mm512_set1_ps(best_d2);
        }
    }
    return best_i;
}

BBX_TARGET_AVX512 static int32_t wosac_dense_filter_d2_avx512(
        const float* __restrict__ d2_in, const float* __restrict__ rmax,
        int32_t n, float tb, int32_t skip_i, int32_t* __restrict__ cand_out) {
    const __m512 vtb = _mm512_set1_ps(tb);
    const __m512 vscale = _mm512_set1_ps(1.0002f);
    const __m512 veps = _mm512_set1_ps(1e-3f);
    const __m512 vzero = _mm512_setzero_ps();
    const __m512 vneg1 = _mm512_set1_ps(-1.0f);
    int32_t nc = 0;
    for (int32_t i = 0; i < n; i += 16) {
        const __m512 vd2 = _mm512_loadu_ps(d2_in + i);
        const __m512 vlim = _mm512_add_ps(vtb, _mm512_loadu_ps(rmax + i));
        const __m512 vlim_hi = _mm512_add_ps(_mm512_mul_ps(vlim, vscale), veps);
        const __mmask16 neg_lim = _mm512_cmp_ps_mask(vlim_hi, vzero, _CMP_LT_OQ);
        const __m512 vthresh2 = _mm512_mask_blend_ps(neg_lim, _mm512_mul_ps(vlim_hi, vlim_hi), vneg1);
        const __mmask16 pruned = _mm512_cmp_ps_mask(vd2, vthresh2, _CMP_GT_OQ);
        const int rem = n - i;
        uint32_t vmask = (rem >= 16) ? 0xFFFFu : ((1u << rem) - 1u);
        if (skip_i >= i && skip_i < i + 16) vmask &= ~(1u << (skip_i - i));
        uint32_t keep = (~static_cast<uint32_t>(pruned)) & vmask;
        while (keep != 0) {
            const int lane = __builtin_ctz(keep);
            keep &= keep - 1u;
            cand_out[nc++] = i + lane;
        }
    }
    return nc;
}

BBX_TARGET_AVX512 static int32_t wosac_dense_filter_xy_avx512(
        float ex, float ey,
        const float* __restrict__ px, const float* __restrict__ py,
        const float* __restrict__ rmax, int32_t n, float tb,
        float* __restrict__ d2_out, int32_t* __restrict__ cand_out) {
    const __m512 vex = _mm512_set1_ps(ex);
    const __m512 vey = _mm512_set1_ps(ey);
    const __m512 vtb = _mm512_set1_ps(tb);
    const __m512 vscale = _mm512_set1_ps(1.0002f);
    const __m512 veps = _mm512_set1_ps(1e-3f);
    const __m512 vzero = _mm512_setzero_ps();
    const __m512 vneg1 = _mm512_set1_ps(-1.0f);
    int32_t nc = 0;
    for (int32_t i = 0; i < n; i += 16) {
        const __m512 dx = _mm512_sub_ps(vex, _mm512_loadu_ps(px + i));
        const __m512 dy = _mm512_sub_ps(vey, _mm512_loadu_ps(py + i));
        const __m512 vd2 = _mm512_add_ps(_mm512_mul_ps(dx, dx), _mm512_mul_ps(dy, dy));
        const __m512 vlim = _mm512_add_ps(vtb, _mm512_loadu_ps(rmax + i));
        const __m512 vlim_hi = _mm512_add_ps(_mm512_mul_ps(vlim, vscale), veps);
        const __mmask16 neg_lim = _mm512_cmp_ps_mask(vlim_hi, vzero, _CMP_LT_OQ);
        const __m512 vthresh2 = _mm512_mask_blend_ps(neg_lim, _mm512_mul_ps(vlim_hi, vlim_hi), vneg1);
        const __mmask16 pruned = _mm512_cmp_ps_mask(vd2, vthresh2, _CMP_GT_OQ);
        const int rem = n - i;
        const uint32_t vmask = (rem >= 16) ? 0xFFFFu : ((1u << rem) - 1u);
        uint32_t keep = (~static_cast<uint32_t>(pruned)) & vmask;
        if (keep != 0) {
            alignas(64) float tmp[16];
            _mm512_store_ps(tmp, vd2);
            while (keep != 0) {
                const int lane = __builtin_ctz(keep);
                keep &= keep - 1u;
                d2_out[nc] = tmp[lane];
                cand_out[nc] = i + lane;
                nc++;
            }
        }
    }
    return nc;
}

BBX_TARGET_AVX2 static int32_t wosac_dense_seed_d2_avx2(
        float ex, float ey,
        const float* __restrict__ px, const float* __restrict__ py,
        const int32_t* __restrict__ rep_k, const int32_t* __restrict__ cnt,
        int32_t se, int32_t n, float* __restrict__ d2_out) {
    const __m256 vex = _mm256_set1_ps(ex);
    const __m256 vey = _mm256_set1_ps(ey);
    float best_d2 = std::numeric_limits<float>::infinity();
    int32_t best_i = -1;
    __m256 vbest = _mm256_set1_ps(best_d2);
    for (int32_t i = 0; i < n; i += 8) {
        const __m256 dx = _mm256_sub_ps(vex, _mm256_loadu_ps(px + i));
        const __m256 dy = _mm256_sub_ps(vey, _mm256_loadu_ps(py + i));
        const __m256 d2 = _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy));
        _mm256_storeu_ps(d2_out + i, d2);
        const int rem = n - i;
        const uint32_t vmask = (rem >= 8) ? 0xFFu : ((1u << rem) - 1u);
        uint32_t m = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(d2, vbest, _CMP_LT_OQ))) & vmask;
        if (m != 0) {
            while (m != 0) {
                const int lane = __builtin_ctz(m);
                m &= m - 1u;
                const int32_t idx = i + lane;
                if (cnt[idx] == 1 && rep_k[idx] == se) continue;
                const float v = d2_out[idx];
                if (v < best_d2) {
                    best_d2 = v;
                    best_i = idx;
                }
            }
            vbest = _mm256_set1_ps(best_d2);
        }
    }
    return best_i;
}

BBX_TARGET_AVX2 static int32_t wosac_dense_filter_d2_avx2(
        const float* __restrict__ d2_in, const float* __restrict__ rmax,
        int32_t n, float tb, int32_t skip_i, int32_t* __restrict__ cand_out) {
    const __m256 vtb = _mm256_set1_ps(tb);
    const __m256 vscale = _mm256_set1_ps(1.0002f);
    const __m256 veps = _mm256_set1_ps(1e-3f);
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vneg1 = _mm256_set1_ps(-1.0f);
    int32_t nc = 0;
    for (int32_t i = 0; i < n; i += 8) {
        const __m256 vd2 = _mm256_loadu_ps(d2_in + i);
        const __m256 vlim = _mm256_add_ps(vtb, _mm256_loadu_ps(rmax + i));
        const __m256 vlim_hi = _mm256_add_ps(_mm256_mul_ps(vlim, vscale), veps);
        const __m256 neg_lim = _mm256_cmp_ps(vlim_hi, vzero, _CMP_LT_OQ);
        const __m256 vthresh2 = _mm256_blendv_ps(_mm256_mul_ps(vlim_hi, vlim_hi), vneg1, neg_lim);
        const uint32_t pruned = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(vd2, vthresh2, _CMP_GT_OQ)));
        const int rem = n - i;
        uint32_t vmask = (rem >= 8) ? 0xFFu : ((1u << rem) - 1u);
        if (skip_i >= i && skip_i < i + 8) vmask &= ~(1u << (skip_i - i));
        uint32_t keep = (~pruned) & vmask;
        while (keep != 0) {
            const int lane = __builtin_ctz(keep);
            keep &= keep - 1u;
            cand_out[nc++] = i + lane;
        }
    }
    return nc;
}

BBX_TARGET_AVX2 static int32_t wosac_dense_filter_xy_avx2(
        float ex, float ey,
        const float* __restrict__ px, const float* __restrict__ py,
        const float* __restrict__ rmax, int32_t n, float tb,
        float* __restrict__ d2_out, int32_t* __restrict__ cand_out) {
    const __m256 vex = _mm256_set1_ps(ex);
    const __m256 vey = _mm256_set1_ps(ey);
    const __m256 vtb = _mm256_set1_ps(tb);
    const __m256 vscale = _mm256_set1_ps(1.0002f);
    const __m256 veps = _mm256_set1_ps(1e-3f);
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vneg1 = _mm256_set1_ps(-1.0f);
    int32_t nc = 0;
    for (int32_t i = 0; i < n; i += 8) {
        const __m256 dx = _mm256_sub_ps(vex, _mm256_loadu_ps(px + i));
        const __m256 dy = _mm256_sub_ps(vey, _mm256_loadu_ps(py + i));
        const __m256 vd2 = _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy));
        const __m256 vlim = _mm256_add_ps(vtb, _mm256_loadu_ps(rmax + i));
        const __m256 vlim_hi = _mm256_add_ps(_mm256_mul_ps(vlim, vscale), veps);
        const __m256 neg_lim = _mm256_cmp_ps(vlim_hi, vzero, _CMP_LT_OQ);
        const __m256 vthresh2 = _mm256_blendv_ps(_mm256_mul_ps(vlim_hi, vlim_hi), vneg1, neg_lim);
        const uint32_t pruned = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(vd2, vthresh2, _CMP_GT_OQ)));
        const int rem = n - i;
        const uint32_t vmask = (rem >= 8) ? 0xFFu : ((1u << rem) - 1u);
        uint32_t keep = (~pruned) & vmask;
        if (keep != 0) {
            alignas(32) float tmp[8];
            _mm256_store_ps(tmp, vd2);
            while (keep != 0) {
                const int lane = __builtin_ctz(keep);
                keep &= keep - 1u;
                d2_out[nc] = tmp[lane];
                cand_out[nc] = i + lane;
                nc++;
            }
        }
    }
    return nc;
}
#endif

BBX_NO_FMA static void wosac_nearest_solve_timestep_grid(
        int64_t E, int64_t RT, int64_t rt, int32_t nv,
        const int64_t* __restrict__ ev_p,
        const int64_t* __restrict__ res_e_p,
        const int32_t* __restrict__ n_to_v,
        const float* __restrict__ vx, const float* __restrict__ vy, const float* __restrict__ vh,
        const float* __restrict__ vsl, const float* __restrict__ vsw, const float* __restrict__ vshr,
        const float* __restrict__ vrmax,
        WosacBoxCache* __restrict__ bcache,
        float* __restrict__ d2_buf,
        int32_t* __restrict__ cand_buf,
        const WosacSpatialGrid& grid,
        bool use_avx2,
        bool use_avx512,
        float* __restrict__ out_p) {
    if (nv <= 1) return;
    bool has_nonfinite_h = false;
    for (int32_t k = 0; k < nv; ++k) {
        if (!std::isfinite(vh[k])) {
            has_nonfinite_h = true;
            break;
        }
    }
    if (has_nonfinite_h) {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        for (int64_t e = 0; e < E; ++e) {
            const int32_t se = n_to_v[ev_p[e]];
            if (se < 0) continue;
            const int64_t out_row = res_e_p ? res_e_p[e] : e;
            out_p[out_row * RT + rt] = qnan;
        }
        return;
    }
    auto eval_sd = [&](int32_t se, int32_t k) -> float {
        if (!bcache[se].ready) {
            build_wosac_box_cache(vx[se], vy[se], vsl[se], vsw[se], vh[se], bcache[se]);
        }
        if (!bcache[k].ready) {
            build_wosac_box_cache(vx[k], vy[k], vsl[k], vsw[k], vh[k], bcache[k]);
        }
#if BBX_HAVE_X86_SIMD
        if (use_avx2) {
            return exact_rounded_box_sd_avx2(bcache[se], vshr[se], bcache[k], vshr[k]);
        }
#endif
        return exact_rounded_box_sd(bcache[se], vshr[se], bcache[k], vshr[k]);
    };

    const int32_t* h_p = grid.head.data();
    const int32_t* nxt_p = grid.next.data();
    const int32_t* cx_p = grid.cell_x.data();
    const int32_t* cy_p = grid.cell_y.data();
    const uint32_t gmask = static_cast<uint32_t>(grid.mask);
    const float cs = grid.cell_size;
    const double inv_cs = static_cast<double>(grid.inv_cell);
    const float max_rmax = grid.max_rmax;
    const int32_t n_nan = static_cast<int32_t>(grid.nan_list.size());
    const int32_t* nan_p = grid.nan_list.data();
    const bool has_dense = grid.has_dense;
    const WosacSpatialGrid::DenseProto* dp_p = has_dense ? grid.dense_protos.data() : nullptr;
    const int32_t* ag_dp = has_dense ? grid.agent_dense_proto.data() : nullptr;

    for (int64_t e = 0; e < E; ++e) {
        const int64_t orig_e = ev_p[e];
        const int32_t se = n_to_v[orig_e];
        if (se < 0) continue;
        const int64_t out_row = res_e_p ? res_e_p[e] : e;
        const float ex = vx[se], ey = vy[se], rmax_e = vrmax[se];

        // Non-finite or extreme ego coordinate: exact single-ego full fallback
        if (!std::isfinite(ex) || !std::isfinite(ey) || !std::isfinite(rmax_e) ||
            !(std::fabs(ex) < 1e9f && std::fabs(ey) < 1e9f)) {
            int64_t one_ev[1] = {orig_e};
            int64_t one_res[1] = {out_row};
            wosac_nearest_solve_timestep(
                1, RT, rt, nv, one_ev, n_to_v, vx, vy, vh, vsl, vsw, vshr, vrmax,
                bcache, d2_buf, cand_buf, use_avx2, out_p, one_res, use_avx512);
            continue;
        }

        // Exact O(1) cache hit for duplicate boxes (count >= 2) in dense pileup cells
        int32_t cache_pid = -1;
        if (has_dense) {
            const int32_t pid = ag_dp[se];
            if (pid >= 0 && dp_p[pid].count >= 2 && dp_p[pid].finite_h) {
                if (grid.proto_sd_ready[static_cast<size_t>(pid)]) {
                    out_p[out_row * RT + rt] = grid.proto_sd_val[static_cast<size_t>(pid)];
                    continue;
                }
                cache_pid = pid;
            }
        }

        auto finish_store = [&](float val) {
            out_p[out_row * RT + rt] = val;
            if (cache_pid >= 0) {
                grid.proto_sd_val[static_cast<size_t>(cache_pid)] = val;
                grid.proto_sd_ready[static_cast<size_t>(cache_pid)] = 1u;
            }
        };

        float best_sd = 1e10f;
        bool got_nan = false;
        for (int32_t ni = 0; ni < n_nan; ++ni) {
            const int32_t k = nan_p[ni];
            if (k == se) continue;
            const float sd = eval_sd(se, k);
            if (std::isnan(sd)) {
                finish_store(sd);
                got_nan = true;
                break;
            }
            if (sd < best_sd) best_sd = sd;
        }
        if (got_nan) continue;

        const int32_t ecx = static_cast<int32_t>(std::floor(static_cast<double>(ex) * inv_cs));
        const int32_t ecy = static_cast<int32_t>(std::floor(static_cast<double>(ey) * inv_cs));
        const float ulp_pad = 8.0f * std::numeric_limits<float>::epsilon() *
            std::max(std::fabs(ex), std::fabs(ey));

        auto scan_cell = [&](int32_t qx, int32_t qy, bool seed_closest) -> bool {
            const int32_t dc_idx = has_dense ? grid.find_dense_cell(qx, qy) : -1;
            if (dc_idx >= 0) {
                const WosacSpatialGrid::DenseCell& dc = grid.dense_cells[static_cast<size_t>(dc_idx)];
                const int32_t p0 = dc.proto_start;
                const int32_t n_dp = dc.proto_end - p0;
                if (n_dp <= 0) return false;
#if BBX_HAVE_X86_SIMD
                if ((use_avx512 || use_avx2) && n_dp >= 16) {
                    const float* dpx = grid.dp_x.data() + p0;
                    const float* dpy = grid.dp_y.data() + p0;
                    const float* dpr = grid.dp_rmax.data() + p0;
                    const int32_t* dpk = grid.dp_rep_k.data() + p0;
                    const int32_t* dpc = grid.dp_count.data() + p0;
                    if (seed_closest) {
                        const int32_t seed_i = use_avx512
                            ? wosac_dense_seed_d2_avx512(ex, ey, dpx, dpy, dpk, dpc, se, n_dp, d2_buf)
                            : wosac_dense_seed_d2_avx2(ex, ey, dpx, dpy, dpk, dpc, se, n_dp, d2_buf);
                        if (seed_i >= 0) {
                            const float sd = eval_sd(se, dpk[seed_i]);
                            if (std::isnan(sd)) {
                                finish_store(sd);
                                return true;
                            }
                            if (sd < best_sd) best_sd = sd;
                        }
                        const float tb = best_sd + 1e-4f + rmax_e + ulp_pad;
                        const int32_t nc = use_avx512
                            ? wosac_dense_filter_d2_avx512(d2_buf, dpr, n_dp, tb, seed_i, cand_buf)
                            : wosac_dense_filter_d2_avx2(d2_buf, dpr, n_dp, tb, seed_i, cand_buf);
                        for (int32_t ci = 0; ci < nc; ++ci) {
                            const int32_t idx = cand_buf[ci];
                            if (dpc[idx] == 1 && dpk[idx] == se) continue;
                            const float lim_hi = (best_sd + 1e-4f + rmax_e + dpr[idx] + ulp_pad) * 1.0002f + 1e-3f;
                            const float thresh2 = (lim_hi < 0.0f) ? -1.0f : (lim_hi * lim_hi);
                            if (!(d2_buf[idx] > thresh2)) {
                                const float sd = eval_sd(se, dpk[idx]);
                                if (std::isnan(sd)) {
                                    finish_store(sd);
                                    return true;
                                }
                                if (sd < best_sd) best_sd = sd;
                            }
                        }
                    } else {
                        const float tb = best_sd + 1e-4f + rmax_e + ulp_pad;
                        const int32_t nc = use_avx512
                            ? wosac_dense_filter_xy_avx512(ex, ey, dpx, dpy, dpr, n_dp, tb, d2_buf, cand_buf)
                            : wosac_dense_filter_xy_avx2(ex, ey, dpx, dpy, dpr, n_dp, tb, d2_buf, cand_buf);
                        for (int32_t ci = 0; ci < nc; ++ci) {
                            const int32_t idx = cand_buf[ci];
                            if (dpc[idx] == 1 && dpk[idx] == se) continue;
                            const float lim_hi = (best_sd + 1e-4f + rmax_e + dpr[idx] + ulp_pad) * 1.0002f + 1e-3f;
                            const float thresh2 = (lim_hi < 0.0f) ? -1.0f : (lim_hi * lim_hi);
                            if (!(d2_buf[ci] > thresh2)) {
                                const float sd = eval_sd(se, dpk[idx]);
                                if (std::isnan(sd)) {
                                    finish_store(sd);
                                    return true;
                                }
                                if (sd < best_sd) best_sd = sd;
                            }
                        }
                    }
                    return false;
                }
#endif
                int32_t seed_pi = -1;
                if (seed_closest) {
                    float best_d2 = std::numeric_limits<float>::infinity();
                    for (int32_t pi = dc.proto_start; pi < dc.proto_end; ++pi) {
                        const WosacSpatialGrid::DenseProto& dp = dp_p[pi];
                        if (dp.count == 1 && dp.rep_k == se) continue;
                        const int32_t k = dp.rep_k;
                        const float dx = ex - vx[k];
                        const float dy = ey - vy[k];
                        const float d2 = dx * dx + dy * dy;
                        if (d2 < best_d2) {
                            best_d2 = d2;
                            seed_pi = pi;
                        }
                    }
                    if (seed_pi >= 0) {
                        const float sd = eval_sd(se, dp_p[seed_pi].rep_k);
                        if (std::isnan(sd)) {
                            finish_store(sd);
                            return true;
                        }
                        if (sd < best_sd) best_sd = sd;
                    }
                }
                for (int32_t pi = dc.proto_start; pi < dc.proto_end; ++pi) {
                    if (pi == seed_pi) continue;
                    const WosacSpatialGrid::DenseProto& dp = dp_p[pi];
                    if (dp.count == 1 && dp.rep_k == se) continue;
                    const int32_t k = dp.rep_k;
                    const float dx = ex - vx[k];
                    const float dy = ey - vy[k];
                    const float d2 = dx * dx + dy * dy;
                    const float lim_hi = (best_sd + 1e-4f + rmax_e + vrmax[k] + ulp_pad) * 1.0002f + 1e-3f;
                    const float thresh2 = (lim_hi < 0.0f) ? -1.0f : (lim_hi * lim_hi);
                    if (!(d2 > thresh2)) {
                        const float sd = eval_sd(se, k);
                        if (std::isnan(sd)) {
                            finish_store(sd);
                            return true;
                        }
                        if (sd < best_sd) best_sd = sd;
                    }
                }
                return false;
            }
            const int32_t b_head = h_p[WosacSpatialGrid::hash_cell(qx, qy) & gmask];
            int32_t seed_k = -1;
            if (seed_closest && b_head >= 0) {
                float best_d2 = std::numeric_limits<float>::infinity();
                for (int32_t k = b_head; k >= 0; k = nxt_p[k]) {
                    if (cx_p[k] == qx && cy_p[k] == qy && k != se) {
                        const float dx = ex - vx[k];
                        const float dy = ey - vy[k];
                        const float d2 = dx * dx + dy * dy;
                        if (d2 < best_d2) {
                            best_d2 = d2;
                            seed_k = k;
                        }
                    }
                }
                if (seed_k >= 0) {
                    const float sd = eval_sd(se, seed_k);
                    if (std::isnan(sd)) {
                        finish_store(sd);
                        return true;
                    }
                    if (sd < best_sd) best_sd = sd;
                }
            }
            int32_t k = b_head;
            while (k >= 0) {
                if (cx_p[k] == qx && cy_p[k] == qy && k != se && k != seed_k) {
                    const float dx = ex - vx[k];
                    const float dy = ey - vy[k];
                    const float d2 = dx * dx + dy * dy;
                    const float lim_hi = (best_sd + 1e-4f + rmax_e + vrmax[k] + ulp_pad) * 1.0002f + 1e-3f;
                    const float thresh2 = (lim_hi < 0.0f) ? -1.0f : (lim_hi * lim_hi);
                    if (!(d2 > thresh2)) {
                        const float sd = eval_sd(se, k);
                        if (std::isnan(sd)) {
                            finish_store(sd);
                            return true;
                        }
                        if (sd < best_sd) best_sd = sd;
                    }
                }
                k = nxt_p[k];
            }
            return false;
        };

        constexpr int32_t kMaxRings = 16;
        bool converged = false;
        for (int32_t ring = 0; ring <= kMaxRings; ++ring) {
            if (ring >= 2) {
                const float max_need = (best_sd + 1e-4f + rmax_e + max_rmax + ulp_pad) * 1.0002f + 1e-3f;
                if (static_cast<float>(ring - 1) * cs > max_need) {
                    converged = true;
                    break;
                }
            }
            if (ring == 0) {
                if (scan_cell(ecx, ecy, true)) { got_nan = true; break; }
            } else {
                for (int32_t dx = -ring; dx <= ring; ++dx) {
                    if (scan_cell(ecx + dx, ecy - ring, false)) { got_nan = true; break; }
                    if (scan_cell(ecx + dx, ecy + ring, false)) { got_nan = true; break; }
                }
                if (got_nan) break;
                for (int32_t dy = -ring + 1; dy <= ring - 1; ++dy) {
                    if (scan_cell(ecx - ring, ecy + dy, false)) { got_nan = true; break; }
                    if (scan_cell(ecx + ring, ecy + dy, false)) { got_nan = true; break; }
                }
                if (got_nan) break;
            }
        }
        if (got_nan) continue;
        if (!converged) {
            // Isolated outlier farther than 16 cells from any neighbor: exact SIMD fallback
            int64_t one_ev[1] = {orig_e};
            int64_t one_res[1] = {out_row};
            wosac_nearest_solve_timestep(
                1, RT, rt, nv, one_ev, n_to_v, vx, vy, vh, vsl, vsw, vshr, vrmax,
                bcache, d2_buf, cand_buf, use_avx2, out_p, one_res, use_avx512);
            if (cache_pid >= 0) {
                grid.proto_sd_val[static_cast<size_t>(cache_pid)] = out_p[out_row * RT + rt];
                grid.proto_sd_ready[static_cast<size_t>(cache_pid)] = 1u;
            }
            continue;
        }
        finish_store(best_sd);
    }
}

BBX_NO_FMA static inline float wosac_ttc_eval_ego_grid(
        float ex, float ey, float eh, float espd, float ehl, float ehw, float spd0,
        const float* __restrict__ vx, const float* __restrict__ vy,
        const float* __restrict__ vh, const float* __restrict__ vspd,
        const float* __restrict__ vhl, const float* __restrict__ vhw,
        int32_t nv,
        float kMaxHeadingDiff, float kMaxHeadingDiffSmall, float kSmallOverlap, float kMaxTTC,
        const WosacSpatialGrid& grid,
        bool use_avx2, WosacTtcCand* __restrict__ cand_buf, bool use_avx512,
        const WosacBoxCache* cached_ego) {
    if (!(espd > 0.0f)) return kMaxTTC;
    if (!std::isfinite(ex) || !std::isfinite(ey) || !std::isfinite(eh) ||
        !std::isfinite(espd) || !std::isfinite(ehl) || !std::isfinite(ehw) ||
        ehl < 0.0f || ehw < 0.0f) {
        return wosac_ttc_eval_ego(
            ex, ey, eh, espd, ehl, ehw, spd0, vx, vy, vh, vspd, vhl, vhw, nv,
            kMaxHeadingDiff, kMaxHeadingDiffSmall, kSmallOverlap, kMaxTTC,
            use_avx2, cand_buf, use_avx512, cached_ego);
    }

    const float max_ld_cap = kMaxTTC * espd * 1.001f + 1e-3f;
    const float cn = (cached_ego && cached_ego->ready) ? cached_ego->c : std::cos(-eh);
    const float sn = (cached_ego && cached_ego->ready) ? (-cached_ego->s) : std::sin(-eh);
    // World forward unit vector is (cos(eh), sin(eh)) = (cn, -sn), left unit is (sn, cn)
    const float fx = cn;
    const float fy = -sn;
    const float lx = sn;
    const float ly = cn;
    const double aabb_pad = std::max(1e-2, 4.0 * static_cast<double>(std::numeric_limits<float>::epsilon()) *
        std::max(std::fabs(static_cast<double>(ex)), std::fabs(static_cast<double>(ey))));
    const double L_max = std::fabs(static_cast<double>(ehl)) + static_cast<double>(max_ld_cap) +
        static_cast<double>(grid.max_hl_hw) + aabb_pad;
    const double W_max = std::fabs(static_cast<double>(ehw)) + static_cast<double>(grid.max_hl_hw) + aabb_pad;

    // AABB of forward corridor [0, L_max] x [-W_max, +W_max] in world coords (double precision)
    const double ex_d = static_cast<double>(ex), ey_d = static_cast<double>(ey);
    const double fx_d = static_cast<double>(fx), fy_d = static_cast<double>(fy);
    const double lx_d = static_cast<double>(lx), ly_d = static_cast<double>(ly);
    const double x00 = ex_d - W_max * lx_d, y00 = ey_d - W_max * ly_d;
    const double x01 = ex_d + W_max * lx_d, y01 = ey_d + W_max * ly_d;
    const double x10 = x00 + L_max * fx_d, y10 = y00 + L_max * fy_d;
    const double x11 = x01 + L_max * fx_d, y11 = y01 + L_max * fy_d;
    const double xmin = std::min(std::min(x00, x01), std::min(x10, x11));
    const double xmax = std::max(std::max(x00, x01), std::max(x10, x11));
    const double ymin = std::min(std::min(y00, y01), std::min(y10, y11));
    const double ymax = std::max(std::max(y00, y01), std::max(y10, y11));

    const double inv_cs = grid.inv_cell;
    const double cx0_d = std::floor(xmin * inv_cs);
    const double cx1_d = std::floor(xmax * inv_cs);
    const double cy0_d = std::floor(ymin * inv_cs);
    const double cy1_d = std::floor(ymax * inv_cs);
    if (!(cx0_d > -2.0e9 && cx1_d < 2.0e9 && cy0_d > -2.0e9 && cy1_d < 2.0e9)) {
        return wosac_ttc_eval_ego(
            ex, ey, eh, espd, ehl, ehw, spd0, vx, vy, vh, vspd, vhl, vhw, nv,
            kMaxHeadingDiff, kMaxHeadingDiffSmall, kSmallOverlap, kMaxTTC,
            use_avx2, cand_buf, use_avx512, cached_ego);
    }
    const int64_t ncx = static_cast<int64_t>(cx1_d - cx0_d) + 1;
    const int64_t ncy = static_cast<int64_t>(cy1_d - cy0_d) + 1;
    if (ncx * ncy > 64) {
        return wosac_ttc_eval_ego(
            ex, ey, eh, espd, ehl, ehw, spd0, vx, vy, vh, vspd, vhl, vhw, nv,
            kMaxHeadingDiff, kMaxHeadingDiffSmall, kSmallOverlap, kMaxTTC,
            use_avx2, cand_buf, use_avx512, cached_ego);
    }

    const int32_t cx0 = static_cast<int32_t>(cx0_d);
    const int32_t cx1 = static_cast<int32_t>(cx1_d);
    const int32_t cy0 = static_cast<int32_t>(cy0_d);
    const int32_t cy1 = static_cast<int32_t>(cy1_d);
    const int32_t* h_p = grid.head.data();
    const int32_t* nxt_p = grid.next.data();
    const int32_t* gcx = grid.cell_x.data();
    const int32_t* gcy = grid.cell_y.data();
    const uint32_t gmask = static_cast<uint32_t>(grid.mask);
    const bool has_dense = grid.has_dense;
    const int32_t* dtp_min_k_p = has_dense ? grid.dtp_min_k.data() : nullptr;

    int32_t nc = 0;
    auto test_cand = [&](int32_t k) {
        const float yd = std::fabs(vh[k] - eh);
        if (!(yd <= kMaxHeadingDiff)) return;
        const float rx = vx[k] - ex;
        const float ry = vy[k] - ey;
        const float rotx = cn * rx - sn * ry;
        const float rx_m_ehl = rotx - ehl;
        if (!(rx_m_ehl > 0.0f)) return;
        const float roty = sn * rx + cn * ry;
        const float abs_roty = std::fabs(roty);
        const float sy_ub = (yd < 1.0f) ? yd : 1.0f;
        const float hl_abs = std::fabs(vhl[k]);
        const float hw_abs = std::fabs(vhw[k]);
        const float lat_off_ub = hl_abs * sy_ub + hw_abs + 1e-5f;
        if (!(abs_roty - ehw - lat_off_ub < 0.0f)) return;
        const float lb = rx_m_ehl - (hl_abs + hw_abs * sy_ub + 1e-5f);
        if (!(lb <= max_ld_cap)) return;
        cand_buf[nc++] = {lb, rotx, abs_roty, yd, k};
    };

    for (int32_t qy = cy0; qy <= cy1; ++qy) {
        for (int32_t qx = cx0; qx <= cx1; ++qx) {
            const int32_t dc_idx = has_dense ? grid.find_dense_cell(qx, qy) : -1;
            if (dc_idx >= 0) {
                const WosacSpatialGrid::DenseCell& dc = grid.dense_cells[static_cast<size_t>(dc_idx)];
                const int32_t t0 = dc.ttc_start;
                const int32_t n_ttc = dc.ttc_end - t0;
#if BBX_HAVE_X86_SIMD
                if ((use_avx512 || use_avx2) && n_ttc >= 16) {
                    const int32_t added = use_avx512
                        ? wosac_ttc_filter_avx512(
                              ex, ey, eh, ehl, ehw, cn, sn, kMaxHeadingDiff, max_ld_cap,
                              grid.dtp_x.data() + t0, grid.dtp_y.data() + t0,
                              grid.dtp_h.data() + t0, grid.dtp_hl.data() + t0,
                              grid.dtp_hw.data() + t0, n_ttc, cand_buf + nc)
                        : wosac_ttc_filter_avx2(
                              ex, ey, eh, ehl, ehw, cn, sn, kMaxHeadingDiff, max_ld_cap,
                              grid.dtp_x.data() + t0, grid.dtp_y.data() + t0,
                              grid.dtp_h.data() + t0, grid.dtp_hl.data() + t0,
                              grid.dtp_hw.data() + t0, n_ttc, cand_buf + nc);
                    for (int32_t ai = 0; ai < added; ++ai) {
                        cand_buf[nc + ai].k = dtp_min_k_p[t0 + cand_buf[nc + ai].k];
                    }
                    nc += added;
                    continue;
                }
#endif
                for (int32_t ti = t0; ti < dc.ttc_end; ++ti) {
                    test_cand(dtp_min_k_p[ti]);
                }
                continue;
            }
            int32_t k = h_p[WosacSpatialGrid::hash_cell(qx, qy) & gmask];
            while (k >= 0) {
                if (gcx[k] == qx && gcy[k] == qy) {
                    test_cand(k);
                }
                k = nxt_p[k];
            }
        }
    }
    for (int32_t k : grid.nan_list) {
        test_cand(k);
    }

    for (int32_t i = 1; i < nc; ++i) {
        const WosacTtcCand cur = cand_buf[i];
        int32_t j = i - 1;
        while (j >= 0 && cand_buf[j].lb > cur.lb) {
            cand_buf[j + 1] = cand_buf[j];
            --j;
        }
        cand_buf[j + 1] = cur;
    }

    float best_ld = 1e10f;
    float best_spd = spd0;
    int32_t best_k = std::numeric_limits<int32_t>::max();
    for (int32_t ci = 0; ci < nc; ++ci) {
        const WosacTtcCand& c = cand_buf[ci];
        if (c.lb > best_ld) break;
        const int32_t k = c.k;
        const float ac = std::fabs(std::cos(c.yd));
        const float as = std::fabs(std::sin(c.yd));
        const float long_dist = c.rotx - ehl - (vhl[k] * ac + vhw[k] * as);
        if (!(long_dist > 0.0f)) continue;
        const float lat_ov = c.abs_roty - ehw - (vhl[k] * as + vhw[k] * ac);
        if (!(lat_ov < 0.0f)) continue;
        if (!(lat_ov < -kSmallOverlap || c.yd <= kMaxHeadingDiffSmall)) continue;
        if (long_dist < best_ld || (long_dist == best_ld && k < best_k)) {
            best_ld = long_dist;
            best_spd = vspd[k];
            best_k = k;
        }
    }
    const float rel_spd = espd - best_spd;
    if (rel_spd > 0.0f) {
        const float ttc = best_ld / rel_spd;
        return (ttc < kMaxTTC) ? ttc : kMaxTTC;
    }
    return kMaxTTC;
}

BBX_NO_FMA std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> wosac_interaction_batch_cpu(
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
        int64_t num_workers) {
    TORCH_CHECK(center_x.device().is_cpu() && center_y.device().is_cpu() && heading.device().is_cpu() &&
                valid.device().is_cpu() && length.device().is_cpu() && width.device().is_cpu() &&
                agent_order.device().is_cpu() && scen_ag_starts.device().is_cpu() &&
                scen_ag_ends.device().is_cpu() && eval_to_result.device().is_cpu() &&
                ref_valid.device().is_cpu(),
                "wosac_interaction_batch_cpu expects CPU tensors");
    auto cx_c = center_x.to(torch::kFloat32).contiguous();
    auto cy_c = center_y.to(torch::kFloat32).contiguous();
    auto h_c = heading.to(torch::kFloat32).contiguous();
    const bool has_valid = (valid.numel() > 0);
    auto v_c = has_valid ? valid.to(torch::kBool).contiguous() : torch::empty({0}, torch::kBool);
    auto len_c = length.to(torch::kFloat32).contiguous();
    auto wid_c = width.to(torch::kFloat32).contiguous();
    auto ag_ord_c = agent_order.to(torch::kInt64).contiguous();
    auto sag_s_c = scen_ag_starts.to(torch::kInt64).contiguous();
    auto sag_e_c = scen_ag_ends.to(torch::kInt64).contiguous();
    auto ev2res_c = eval_to_result.to(torch::kInt64).contiguous();
    auto rv_c = ref_valid.to(torch::kBool).contiguous();

    TORCH_CHECK(cx_c.dim() == 3 && cy_c.sizes() == cx_c.sizes() &&
                h_c.dim() == 3 && h_c.size(0) == cx_c.size(0) && h_c.size(2) == cx_c.size(2) &&
                (h_c.size(1) == cx_c.size(1) || h_c.size(1) == 1),
                "center_x, center_y must be 3D (N, R, T) and heading must be (N, R, T) or (N, 1, T)");
    const int64_t N = cx_c.size(0);
    const int64_t R_full = cx_c.size(1);
    const int64_t R_h_full = h_c.size(1);
    const int64_t T = cx_c.size(2);
    if (has_valid) {
        TORCH_CHECK(v_c.sizes() == cx_c.sizes(), "valid must have shape (N, R, T) when non-empty");
    }
    TORCH_CHECK((len_c.dim() == 1 && len_c.size(0) == N) || (len_c.dim() == 2 && len_c.size(0) == N && len_c.size(1) == 1),
                "length must have shape (N,) or (N, 1)");
    TORCH_CHECK((wid_c.dim() == 1 && wid_c.size(0) == N) || (wid_c.dim() == 2 && wid_c.size(0) == N && wid_c.size(1) == 1),
                "width must have shape (N,) or (N, 1)");
    TORCH_CHECK(ag_ord_c.dim() == 1, "agent_order must be 1D");
    const int64_t M_ag = ag_ord_c.size(0);
    TORCH_CHECK(sag_s_c.dim() == 1 && sag_e_c.dim() == 1 && sag_s_c.size(0) == sag_e_c.size(0),
                "scen_ag_starts and scen_ag_ends must be 1D with equal length");
    const int64_t S = sag_s_c.size(0);
    TORCH_CHECK(ev2res_c.dim() == 1 && ev2res_c.size(0) == N, "eval_to_result must have shape (N,)");
    const bool rv_ok = (rv_c.dim() == 3 && rv_c.size(0) == N && rv_c.size(1) == 1 && rv_c.size(2) == T) ||
                       (rv_c.dim() == 2 && rv_c.size(0) == N && rv_c.size(1) == T);
    TORCH_CHECK(rv_ok, "ref_valid must have shape (N, 1, T) or (N, T)");
    TORCH_CHECK(E >= 0, "E must be non-negative");
    TORCH_CHECK(R_use >= 1 && R_use <= R_full, "Invalid R_use");
    TORCH_CHECK(seconds_per_step > 0.0, "seconds_per_step must be positive");

    const int64_t* ag_ord_p = ag_ord_c.data_ptr<int64_t>();
    const int64_t* sag_s_p = sag_s_c.data_ptr<int64_t>();
    const int64_t* sag_e_p = sag_e_c.data_ptr<int64_t>();
    const int64_t* ev2res_p = ev2res_c.data_ptr<int64_t>();
    for (int64_t i = 0; i < M_ag; ++i) {
        TORCH_CHECK(ag_ord_p[i] >= 0 && ag_ord_p[i] < N, "agent_order out of bounds");
    }
    for (int64_t s = 0; s < S; ++s) {
        TORCH_CHECK(sag_s_p[s] >= 0 && sag_s_p[s] <= sag_e_p[s] && sag_e_p[s] <= M_ag,
                    "scen_ag_starts/ends out of bounds");
    }
    for (int64_t n = 0; n < N; ++n) {
        TORCH_CHECK(ev2res_p[n] == -1 || (ev2res_p[n] >= 0 && ev2res_p[n] < E),
                    "eval_to_result entry out of bounds");
    }

    constexpr float kLargeDist = 1e10f;
    constexpr float kMaxTTC = 5.0f;
    constexpr float kCollThresh = 0.0f;
    auto fopts = torch::TensorOptions().dtype(torch::kFloat32);
    auto bopts = torch::TensorOptions().dtype(torch::kBool);
    auto dist_out = torch::empty({E, R_use, T}, fopts);
    auto coll_ind = torch::empty({E, R_use}, bopts);
    auto ttc_out = torch::empty({E, R_use, T}, fopts);
    if (E == 0 || S == 0 || T == 0) {
        if (E > 0 && T > 0) {
            dist_out.fill_(kLargeDist);
            ttc_out.fill_(kMaxTTC);
        }
        coll_ind.zero_();
        return {dist_out, coll_ind, ttc_out};
    }

    const float* cx_p = cx_c.data_ptr<float>();
    const float* cy_p = cy_c.data_ptr<float>();
    const float* h_p = h_c.data_ptr<float>();
    const bool* v_p = has_valid ? v_c.data_ptr<bool>() : nullptr;
    const float* len_p = len_c.data_ptr<float>();
    const float* wid_p = wid_c.data_ptr<float>();
    const bool* rv_p = rv_c.data_ptr<bool>();

    float* dist_p = dist_out.data_ptr<float>();
    bool* coll_p = coll_ind.data_ptr<bool>();
    float* ttc_p = ttc_out.data_ptr<float>();

    const float crf_half = static_cast<float>(0.5 * corner_rounding_factor);
    const float inv_dt = static_cast<float>(1.0 / seconds_per_step);
    const float kMaxHeadingDiff = static_cast<float>(75.0 * M_PI / 180.0);
    const float kMaxHeadingDiffSmall = static_cast<float>(10.0 * M_PI / 180.0);
    constexpr float kSmallOverlap = 0.5f;
    const int64_t RT = R_use * T;
    const int64_t T_mid = (T > 2) ? (T - 2) : 0;
    const bool use_avx512 = bbx_cpu_has_avx512f_avx2();
    const bool use_avx2 = bbx_cpu_has_avx2();

    // Mark eval rows actively processed by scenarios with N > 1; initialize uncovered rows in parallel
    std::vector<uint8_t> covered(static_cast<size_t>(E), 0u);
    int64_t covered_cnt = 0;
    for (int64_t s = 0; s < S; ++s) {
        const int64_t ag0 = sag_s_p[s], ag1 = sag_e_p[s];
        if (ag1 - ag0 <= 1) continue;
        for (int64_t i = ag0; i < ag1; ++i) {
            const int64_t re = ev2res_p[ag_ord_p[i]];
            if (re >= 0 && !covered[static_cast<size_t>(re)]) {
                covered[static_cast<size_t>(re)] = 1u;
                ++covered_cnt;
            }
        }
    }
    if (covered_cnt < E) {
        bbx_parallel_for_chunks(E, num_workers, 32, [&](int64_t e0, int64_t e1, int64_t) {
            for (int64_t e = e0; e < e1; ++e) {
                if (covered[static_cast<size_t>(e)]) continue;
                float* dp = dist_p + e * RT;
                float* tp = ttc_p + e * RT;
                for (int64_t i = 0; i < RT; ++i) {
                    dp[i] = kLargeDist;
                    tp[i] = kMaxTTC;
                }
                bool* cp = coll_p + e * R_use;
                for (int64_t r = 0; r < R_use; ++r) cp[r] = false;
            }
        });
    }

    // LPT sort scenarios by N_ag^2 descending so heaviest scenarios run first
    std::vector<int64_t> scen_lpt(static_cast<size_t>(S));
    std::iota(scen_lpt.begin(), scen_lpt.end(), 0);
    if (num_workers > 1 && S > 1) {
        std::vector<int64_t> weights(static_cast<size_t>(S));
        for (int64_t s = 0; s < S; ++s) {
            const int64_t na = sag_e_p[s] - sag_s_p[s];
            weights[s] = na * na;
        }
        std::sort(scen_lpt.begin(), scen_lpt.end(), [&](int64_t a, int64_t b) {
            return weights[a] > weights[b];
        });
    }

    struct WorkerScratch {
        int64_t cached_s = -1;
        std::vector<int64_t> local_ev, res_ev, orig_ev;
        std::vector<float> r_sl, r_sw, r_shr, r_rmax, r_hl, r_hw;
        std::vector<float> tx, ty, th, tspd, spd_row;
        std::vector<uint8_t> tv;
        std::vector<int32_t> n_to_v;
        std::vector<float> vx, vy, vh, vsl, vsw, vshr, vrmax, vhl, vhw, vspd, d2_buf;
        std::vector<int32_t> cand_buf;
        std::vector<WosacBoxCache> bcache;
        std::vector<WosacTtcCand> ttc_cand_buf;
        WosacSpatialGrid grid;
    };
    // Build (scenario, rollout_chunk, timestep_chunk) tasks so both normal multi-scenario
    // splits and merged/large-scenario splits (e.g. S=1, N=38,000) saturate all workers
    // with zero race conditions and bit-exact 0-ULP outputs.
    struct InterTask {
        int64_t s;
        int64_t r0;
        int64_t r1;
        int64_t t0;
        int64_t t1;
    };
    const int64_t r_chunk = (num_workers > 1 && R_use > 1)
        ? std::max<int64_t>(1, std::min<int64_t>(R_use, (S * R_use) / (num_workers * 8)))
        : R_use;
    bool any_t_split = false;
    std::vector<InterTask> tasks;
    tasks.reserve(static_cast<size_t>(S) * static_cast<size_t>((R_use + r_chunk - 1) / r_chunk));
    for (int64_t job_idx = 0; job_idx < S; ++job_idx) {
        const int64_t s = scen_lpt[static_cast<size_t>(job_idx)];
        const int64_t n_ag = sag_e_p[s] - sag_s_p[s];
        if (n_ag <= 1) continue;
        // Aim for >= 4x tasks per worker on large merged scenarios (e.g. S=1, N=34k) so
        // every thread stays balanced and per-thread L3 scratch stays compact.
        const int64_t target_tasks_t = num_workers * 4;
        const bool split_t = (num_workers > 1 && S * R_use < target_tasks_t && n_ag > 128 && T >= 8);
        const int64_t t_chunks = split_t
            ? std::max<int64_t>(1, std::min<int64_t>(T, (target_tasks_t + S * R_use - 1) / std::max<int64_t>(1, S * R_use)))
            : 1;
        const int64_t t_step = (T + t_chunks - 1) / t_chunks;
        if (t_chunks > 1) any_t_split = true;
        for (int64_t r0 = 0; r0 < R_use; r0 += r_chunk) {
            const int64_t r1 = std::min<int64_t>(R_use, r0 + r_chunk);
            for (int64_t t0 = 0; t0 < T; t0 += t_step) {
                const int64_t t1 = std::min<int64_t>(T, t0 + t_step);
                tasks.push_back({s, r0, r1, t0, t1});
            }
        }
    }
    if (any_t_split) {
        coll_ind.zero_();
    }
    const int64_t n_tasks = static_cast<int64_t>(tasks.size());
    const int64_t n_threads = std::max<int64_t>(1, std::min<int64_t>(num_workers, std::max<int64_t>(1, n_tasks)));
    std::vector<WorkerScratch> scratches(static_cast<size_t>(n_threads));

    bbx_parallel_for_workers(n_tasks, n_threads, [&](int64_t t_idx, int64_t tid) {
        const InterTask& tk = tasks[static_cast<size_t>(t_idx)];
        const int64_t s = tk.s;
        const int64_t ag0 = sag_s_p[s], ag1 = sag_e_p[s];
        const int64_t N = ag1 - ag0;
        if (N <= 1) return;

        WorkerScratch& ws = scratches[static_cast<size_t>(tid)];
        const int64_t t0 = tk.t0;
        const int64_t t1 = tk.t1;
        const int64_t T_loc = t1 - t0;
        const bool full_t = (t0 == 0 && t1 == T);

        const size_t Nu = static_cast<size_t>(N);
        const size_t N_stride = (Nu + 15u) & ~static_cast<size_t>(15u);
        const size_t N_pad = N_stride + 16u;
        const size_t TN = static_cast<size_t>(T_loc) * N_stride;

        if (ws.cached_s != s) {
            ws.local_ev.clear();
            ws.res_ev.clear();
            ws.orig_ev.clear();
            for (int64_t n = 0; n < N; ++n) {
                const int64_t orig_n = ag_ord_p[ag0 + n];
                const int64_t re = ev2res_p[orig_n];
                if (re >= 0) {
                    ws.local_ev.push_back(n);
                    ws.res_ev.push_back(re);
                    ws.orig_ev.push_back(orig_n);
                }
            }
            ws.cached_s = s;
            if (ws.local_ev.empty()) return;
            ws.r_sl.resize(N_pad); ws.r_sw.resize(N_pad); ws.r_shr.resize(N_pad);
            ws.r_rmax.resize(N_pad); ws.r_hl.resize(N_pad); ws.r_hw.resize(N_pad);
            ws.n_to_v.resize(Nu);
            for (int64_t n = 0; n < N; ++n) {
                const int64_t orig_n = ag_ord_p[ag0 + n];
                const float l = len_p[orig_n];
                const float w = wid_p[orig_n];
                const float min_lw = (l < w) ? l : w;
                const float shr = min_lw * crf_half;
                const float sl = l - 2.0f * shr;
                const float sw = w - 2.0f * shr;
                ws.r_sl[n] = sl;
                ws.r_sw[n] = sw;
                ws.r_shr[n] = shr;
                ws.r_rmax[n] = 0.5f * std::sqrt(sl * sl + sw * sw) + shr;
                ws.r_hl[n] = l * 0.5f;
                ws.r_hw[n] = w * 0.5f;
                ws.n_to_v[n] = static_cast<int32_t>(n);
            }
            for (size_t p = Nu; p < N_pad; ++p) {
                ws.r_sl[p] = 0.0f; ws.r_sw[p] = 0.0f; ws.r_shr[p] = 0.0f;
                ws.r_rmax[p] = 0.0f; ws.r_hl[p] = 0.0f; ws.r_hw[p] = 0.0f;
            }
        } else if (ws.local_ev.empty()) {
            return;
        }
        const int64_t E_s = static_cast<int64_t>(ws.local_ev.size());
        if (!has_valid && ws.n_to_v.size() < Nu) {
            ws.n_to_v.resize(Nu);
            for (int64_t n = 0; n < N; ++n) ws.n_to_v[n] = static_cast<int32_t>(n);
        }
        if (ws.tx.size() < TN + 16u) {
            ws.tx.resize(TN + 16u); ws.ty.resize(TN + 16u); ws.th.resize(TN + 16u);
        }
        if (has_valid && ws.tv.size() < TN) ws.tv.resize(TN);
        if (T_mid > 0) {
            if (ws.tspd.size() < TN + 16u) ws.tspd.resize(TN + 16u);
            if (ws.spd_row.size() < static_cast<size_t>(T_mid)) ws.spd_row.resize(static_cast<size_t>(T_mid));
        }
        if (ws.vx.size() < N_pad) {
            ws.vx.assign(N_pad, 0.0f); ws.vy.assign(N_pad, 0.0f); ws.vh.assign(N_pad, 0.0f);
            ws.vsl.assign(N_pad, 0.0f); ws.vsw.assign(N_pad, 0.0f);
            ws.vshr.assign(N_pad, 0.0f); ws.vrmax.assign(N_pad, 0.0f);
            ws.vhl.assign(N_pad, 0.0f); ws.vhw.assign(N_pad, 0.0f);
            ws.vspd.assign(N_pad, 0.0f); ws.d2_buf.assign(N_pad, 0.0f);
        }
        if (ws.cand_buf.size() < Nu) ws.cand_buf.resize(Nu);
        if (ws.bcache.size() < Nu) ws.bcache.resize(Nu);
        if (ws.ttc_cand_buf.size() < Nu) ws.ttc_cand_buf.resize(Nu);

        const int64_t* ev_local_p = ws.local_ev.data();
        const int64_t* res_ev_p = ws.res_ev.data();
        const int64_t* orig_ev_p = ws.orig_ev.data();

        for (int64_t r = tk.r0; r < tk.r1; ++r) {
            // Parallel worker-local initialization
            for (int64_t e = 0; e < E_s; ++e) {
                const int64_t re = res_ev_p[e];
                if (!any_t_split) {
                    coll_p[re * R_use + r] = false;
                }
                float* ttc_row = ttc_p + re * RT + r * T;
                if (T <= 2) {
                    for (int64_t t = t0; t < t1; ++t) ttc_row[t] = kMaxTTC;
                } else {
                    if (t0 == 0) ttc_row[0] = kMaxTTC;
                    if (t1 == T) ttc_row[T - 1] = kMaxTTC;
                }
                if (has_valid) {
                    float* dist_row = dist_p + re * RT + r * T;
                    for (int64_t t = t0; t < t1; ++t) dist_row[t] = kLargeDist;
                }
            }
            // Single shared (N, T_loc) -> (T_loc, N_stride) transpose + speed calculation
            const int64_t hr = (R_h_full == 1) ? 0 : r;
            const int64_t t_spd_lo = std::max<int64_t>(1, t0);
            const int64_t t_spd_hi = std::min<int64_t>(T - 1, t1);
            for (int64_t n = 0; n < N; ++n) {
                const int64_t orig_n = ag_ord_p[ag0 + n];
                const int64_t src_off = (orig_n * R_full + r) * T;
                const int64_t h_off = (orig_n * R_h_full + hr) * T;
                const float* sx = cx_p + src_off;
                const float* sy = cy_p + src_off;
                const float* sh = h_p + h_off;
                for (int64_t tl = 0; tl < T_loc; ++tl) {
                    const int64_t t = t0 + tl;
                    const size_t dst = static_cast<size_t>(tl) * N_stride + static_cast<size_t>(n);
                    ws.tx[dst] = sx[t];
                    ws.ty[dst] = sy[t];
                    ws.th[dst] = sh[t];
                }
                if (has_valid) {
                    const bool* sv = v_p + src_off;
                    for (int64_t tl = 0; tl < T_loc; ++tl) {
                        ws.tv[static_cast<size_t>(tl) * N_stride + static_cast<size_t>(n)] = sv[t0 + tl] ? 1u : 0u;
                    }
                }
                if (t_spd_lo < t_spd_hi) {
                    if (full_t) {
#if BBX_HAVE_X86_SIMD
                        if (use_avx2) {
                            wosac_ttc_speed_avx2(sx, sy, T_mid, inv_dt, ws.spd_row.data());
                        } else
#endif
                        {
                            for (int64_t tm = 0; tm < T_mid; ++tm) {
                                const float dx = (sx[tm + 2] - sx[tm]) * 0.5f;
                                const float dy = (sy[tm + 2] - sy[tm]) * 0.5f;
                                ws.spd_row[tm] = std::sqrt(dx * dx + dy * dy) * inv_dt;
                            }
                        }
                        for (int64_t tm = 0; tm < T_mid; ++tm) {
                            ws.tspd[static_cast<size_t>(tm + 1) * N_stride + static_cast<size_t>(n)] = ws.spd_row[tm];
                        }
                    } else {
                        for (int64_t t = t_spd_lo; t < t_spd_hi; ++t) {
                            const float dx = (sx[t + 1] - sx[t - 1]) * 0.5f;
                            const float dy = (sy[t + 1] - sy[t - 1]) * 0.5f;
                            ws.tspd[static_cast<size_t>(t - t0) * N_stride + static_cast<size_t>(n)] =
                                std::sqrt(dx * dx + dy * dy) * inv_dt;
                        }
                    }
                }
            }

            for (int64_t tl = 0; tl < T_loc; ++tl) {
                const int64_t t = t0 + tl;
                const int64_t rt = r * T + t;
                const size_t t_base = static_cast<size_t>(tl) * N_stride;
                const float* tx_t = ws.tx.data() + t_base;
                const float* ty_t = ws.ty.data() + t_base;
                const float* th_t = ws.th.data() + t_base;
                const bool do_ttc = (t >= 1 && t <= T - 2);
                const float* tspd_t = do_ttc ? (ws.tspd.data() + t_base) : nullptr;

                int32_t nv = 0;
                const float* p_vx = nullptr;
                const float* p_vy = nullptr;
                const float* p_vh = nullptr;
                const float* p_vsl = nullptr;
                const float* p_vsw = nullptr;
                const float* p_vshr = nullptr;
                const float* p_vrmax = nullptr;
                const float* p_vhl = nullptr;
                const float* p_vhw = nullptr;
                const float* p_vspd = nullptr;

                if (!has_valid) {
                    nv = static_cast<int32_t>(N);
                    p_vx = tx_t;
                    p_vy = ty_t;
                    p_vh = th_t;
                    p_vsl = ws.r_sl.data();
                    p_vsw = ws.r_sw.data();
                    p_vshr = ws.r_shr.data();
                    p_vrmax = ws.r_rmax.data();
                    p_vhl = ws.r_hl.data();
                    p_vhw = ws.r_hw.data();
                    p_vspd = tspd_t;
                    for (int64_t n = 0; n < N; ++n) {
                        ws.bcache[n].ready = 0u;
                    }
                } else {
                    const uint8_t* tv_t = ws.tv.data() + t_base;
                    for (int64_t n = 0; n < N; ++n) {
                        if (!tv_t[n]) {
                            ws.n_to_v[n] = -1;
                            continue;
                        }
                        const int32_t slot = nv++;
                        ws.n_to_v[n] = slot;
                        ws.vx[slot] = tx_t[n];
                        ws.vy[slot] = ty_t[n];
                        ws.vh[slot] = th_t[n];
                        ws.vsl[slot] = ws.r_sl[n];
                        ws.vsw[slot] = ws.r_sw[n];
                        ws.vshr[slot] = ws.r_shr[n];
                        ws.vrmax[slot] = ws.r_rmax[n];
                        if (do_ttc) {
                            ws.vhl[slot] = ws.r_hl[n];
                            ws.vhw[slot] = ws.r_hw[n];
                            ws.vspd[slot] = tspd_t[n];
                        }
                        ws.bcache[slot].ready = 0u;
                    }
                    p_vx = ws.vx.data();
                    p_vy = ws.vy.data();
                    p_vh = ws.vh.data();
                    p_vsl = ws.vsl.data();
                    p_vsw = ws.vsw.data();
                    p_vshr = ws.vshr.data();
                    p_vrmax = ws.vrmax.data();
                    p_vhl = ws.vhl.data();
                    p_vhw = ws.vhw.data();
                    p_vspd = ws.vspd.data();
                }

                const bool use_grid = (nv > 128);
                if (use_grid) {
                    ws.grid.build(p_vx, p_vy, p_vh, p_vsl, p_vsw, p_vshr, p_vrmax, p_vhl, p_vhw, p_vspd, nv, do_ttc);
                    wosac_nearest_solve_timestep_grid(
                        E_s, RT, rt, nv, ev_local_p, res_ev_p, ws.n_to_v.data(),
                        p_vx, p_vy, p_vh,
                        p_vsl, p_vsw, p_vshr, p_vrmax,
                        ws.bcache.data(), ws.d2_buf.data(), ws.cand_buf.data(),
                        ws.grid, use_avx2, use_avx512, dist_p);
                } else {
                    wosac_nearest_solve_timestep(
                        E_s, RT, rt, nv, ev_local_p, ws.n_to_v.data(),
                        p_vx, p_vy, p_vh,
                        p_vsl, p_vsw, p_vshr, p_vrmax,
                        ws.bcache.data(), ws.d2_buf.data(), ws.cand_buf.data(),
                        use_avx2, dist_p, res_ev_p, use_avx512);
                }

                // Fused collision indication reduction (avoids 137 MB (E, R, T) bool buffer)
                for (int64_t e = 0; e < E_s; ++e) {
                    const int64_t re = res_ev_p[e];
                    if (rv_p[orig_ev_p[e] * T + t] && dist_p[re * RT + rt] < kCollThresh) {
                        if (any_t_split) {
                            __atomic_store_n(reinterpret_cast<uint8_t*>(coll_p + re * R_use + r), 1u, __ATOMIC_RELAXED);
                        } else {
                            coll_p[re * R_use + r] = true;
                        }
                    }
                }

                if (do_ttc) {
                    const float spd0 = tspd_t[0];
                    for (int64_t e = 0; e < E_s; ++e) {
                        const int64_t ln = ev_local_p[e];
                        const int64_t re = res_ev_p[e];
                        const int32_t se = ws.n_to_v[ln];
                        const WosacBoxCache* ego_bc = (se >= 0) ? &ws.bcache[se] : nullptr;
                        if (use_grid) {
                            ttc_p[re * RT + rt] = wosac_ttc_eval_ego_grid(
                                tx_t[ln], ty_t[ln], th_t[ln], tspd_t[ln],
                                ws.r_hl[ln], ws.r_hw[ln], spd0,
                                p_vx, p_vy, p_vh, p_vspd,
                                p_vhl, p_vhw, nv,
                                kMaxHeadingDiff, kMaxHeadingDiffSmall, kSmallOverlap, kMaxTTC,
                                ws.grid, use_avx2, ws.ttc_cand_buf.data(), use_avx512, ego_bc);
                        } else {
                            ttc_p[re * RT + rt] = wosac_ttc_eval_ego(
                                tx_t[ln], ty_t[ln], th_t[ln], tspd_t[ln],
                                ws.r_hl[ln], ws.r_hw[ln], spd0,
                                p_vx, p_vy, p_vh, p_vspd,
                                p_vhl, p_vhw, nv,
                                kMaxHeadingDiff, kMaxHeadingDiffSmall, kSmallOverlap, kMaxTTC,
                                use_avx2, ws.ttc_cand_buf.data(), use_avx512, ego_bc);
                        }
                    }
                }
            }
        }
    });

    return {dist_out, coll_ind, ttc_out};
}

// ============================================================================
// Exact WOSAC CPU Histogram Log-Likelihood & Kinematic Feature Kernels
// ============================================================================
template <typename TLog, typename TSim>
BBX_NO_FMA static void wosac_histogram_ll_timeseries_impl(
        const TLog* log_p,
        const TSim* sim_p,
        double* out_p,
        int64_t A, int64_t R, int64_t T,
        double min_val, double max_val,
        int64_t num_bins, double additive_smoothing,
        bool treat_timesteps_independently) {
    std::vector<double> edges(static_cast<size_t>(num_bins) + 1);
    edges[0] = min_val;
    const bool valid_range = (num_bins > 1 && max_val > min_val);
    const double step = valid_range ? ((max_val - min_val) / static_cast<double>(num_bins)) : 0.0;
    const double inv_step = (valid_range && step > 0.0) ? (1.0 / step) : 0.0;
    if (num_bins > 1) {
        for (int64_t b = 1; b < num_bins; ++b) {
            edges[b] = static_cast<double>(b) * step + min_val;
        }
    }
    edges[num_bins] = max_val;
    const double* ep = edges.data();
    const double smooth_total = static_cast<double>(num_bins) * additive_smoothing;
    const int64_t last_bin = num_bins - 1;

    auto find_bin = [=](double v) -> int64_t {
        if (!valid_range) return last_bin;
        const double vc = (v < min_val) ? min_val : ((v > max_val) ? max_val : v);
        int64_t b = static_cast<int64_t>((vc - min_val) * inv_step);
        if (b < 0) b = 0;
        else if (b > last_bin) b = last_bin;
        while (b < last_bin && vc >= ep[b + 1]) ++b;
        while (b > 0 && vc < ep[b]) --b;
        return b;
    };

    const int64_t RT = R * T;
    if (treat_timesteps_independently) {
        at::parallel_for(0, A, 16, [&](int64_t a0, int64_t a1) {
            int64_t stack_counts[64];
            double stack_logp[64];
            std::vector<int64_t> heap_counts;
            std::vector<double> heap_logp;
            int64_t* counts = stack_counts;
            double* logp = stack_logp;
            if (num_bins > 64) {
                heap_counts.resize(static_cast<size_t>(num_bins));
                heap_logp.resize(static_cast<size_t>(num_bins));
                counts = heap_counts.data();
                logp = heap_logp.data();
            }

            for (int64_t a = a0; a < a1; ++a) {
                std::memset(counts, 0, static_cast<size_t>(num_bins) * sizeof(int64_t));
                const TSim* sp = sim_p + a * RT;
                int64_t valid_cnt = 0;
                for (int64_t idx = 0; idx < RT; ++idx) {
                    const double sv = static_cast<double>(sp[idx]);
                    if (std::isnan(sv)) continue;
                    counts[find_bin(sv)]++;
                    ++valid_cnt;
                }
                const double denom = static_cast<double>(valid_cnt) + smooth_total;
                for (int64_t b = 0; b < num_bins; ++b) {
                    logp[b] = std::log((static_cast<double>(counts[b]) + additive_smoothing) / denom);
                }
                const TLog* lp = log_p + a * T;
                double* op = out_p + a * T;
                for (int64_t t = 0; t < T; ++t) {
                    const double lv = static_cast<double>(lp[t]);
                    const int64_t lb = std::isnan(lv) ? last_bin : find_bin(lv);
                    op[t] = logp[lb];
                }
            }
        });
    } else {
        at::parallel_for(0, A, 16, [&](int64_t a0, int64_t a1) {
            for (int64_t a = a0; a < a1; ++a) {
                const TSim* sp = sim_p + a * RT;
                const TLog* lp = log_p + a * T;
                double* op = out_p + a * T;
                for (int64_t t = 0; t < T; ++t) {
                    const double lv = static_cast<double>(lp[t]);
                    const int64_t lb = std::isnan(lv) ? last_bin : find_bin(lv);
                    int64_t match_cnt = 0;
                    int64_t valid_cnt = 0;
                    if (!valid_range) {
                        for (int64_t r = 0; r < R; ++r) {
                            const double sv = static_cast<double>(sp[r * T + t]);
                            if (!std::isnan(sv)) {
                                ++valid_cnt;
                                ++match_cnt;
                            }
                        }
                    } else if (lb == 0) {
                        const double hi = ep[1];
                        for (int64_t r = 0; r < R; ++r) {
                            const double sv = static_cast<double>(sp[r * T + t]);
                            if (std::isnan(sv)) continue;
                            ++valid_cnt;
                            if (sv < hi) ++match_cnt;
                        }
                    } else if (lb == last_bin) {
                        const double lo = ep[last_bin];
                        for (int64_t r = 0; r < R; ++r) {
                            const double sv = static_cast<double>(sp[r * T + t]);
                            if (std::isnan(sv)) continue;
                            ++valid_cnt;
                            if (sv >= lo) ++match_cnt;
                        }
                    } else {
                        const double lo = ep[lb];
                        const double hi = ep[lb + 1];
                        for (int64_t r = 0; r < R; ++r) {
                            const double sv = static_cast<double>(sp[r * T + t]);
                            if (std::isnan(sv)) continue;
                            ++valid_cnt;
                            if (sv >= lo && sv < hi) ++match_cnt;
                        }
                    }
                    const double denom = static_cast<double>(valid_cnt) + smooth_total;
                    op[t] = std::log((static_cast<double>(match_cnt) + additive_smoothing) / denom);
                }
            }
        });
    }
}

torch::Tensor wosac_histogram_ll_timeseries_cpu(
        torch::Tensor log_values,
        torch::Tensor sim_values,
        double min_val,
        double max_val,
        int64_t num_bins,
        double additive_smoothing,
        bool treat_timesteps_independently) {
    TORCH_CHECK(log_values.device().is_cpu() && sim_values.device().is_cpu(),
                "wosac_histogram_ll_timeseries_cpu expects CPU tensors");
    TORCH_CHECK(log_values.dim() == 3 && sim_values.dim() == 3,
                "log_values and sim_values must be 3D tensors");
    TORCH_CHECK(log_values.size(1) == 1,
                "log_values must have shape (A, 1, T), got ", log_values.sizes());
    const int64_t A = sim_values.size(0);
    const int64_t R = sim_values.size(1);
    const int64_t T = sim_values.size(2);
    TORCH_CHECK(log_values.size(0) == A && log_values.size(2) == T,
                "log_values and sim_values shape mismatch");
    TORCH_CHECK(num_bins >= 1, "num_bins must be >= 1, got ", num_bins);

    auto lc = log_values.contiguous();
    auto sc = sim_values.contiguous();
    auto out = torch::empty({A, T}, torch::TensorOptions().dtype(torch::kFloat64));
    if (A == 0 || T == 0) return out;

    const auto lt = lc.scalar_type();
    const auto st = sc.scalar_type();
    TORCH_CHECK((lt == torch::kFloat32 || lt == torch::kFloat64) &&
                (st == torch::kFloat32 || st == torch::kFloat64),
                "wosac_histogram_ll_timeseries_cpu expects float32 or float64 tensors");

    double* out_p = out.data_ptr<double>();
    if (lt == torch::kFloat32 && st == torch::kFloat32) {
        wosac_histogram_ll_timeseries_impl(
            lc.data_ptr<float>(), sc.data_ptr<float>(), out_p,
            A, R, T, min_val, max_val, num_bins, additive_smoothing, treat_timesteps_independently);
    } else if (lt == torch::kFloat64 && st == torch::kFloat64) {
        wosac_histogram_ll_timeseries_impl(
            lc.data_ptr<double>(), sc.data_ptr<double>(), out_p,
            A, R, T, min_val, max_val, num_bins, additive_smoothing, treat_timesteps_independently);
    } else if (lt == torch::kFloat32 && st == torch::kFloat64) {
        wosac_histogram_ll_timeseries_impl(
            lc.data_ptr<float>(), sc.data_ptr<double>(), out_p,
            A, R, T, min_val, max_val, num_bins, additive_smoothing, treat_timesteps_independently);
    } else {
        wosac_histogram_ll_timeseries_impl(
            lc.data_ptr<double>(), sc.data_ptr<float>(), out_p,
            A, R, T, min_val, max_val, num_bins, additive_smoothing, treat_timesteps_independently);
    }
    return out;
}

static inline double bbx_wrap_angle_py(double angle) {
    if (!std::isfinite(angle)) return std::numeric_limits<double>::quiet_NaN();
    constexpr double kPi = 3.141592653589793238462643383279502884;
    constexpr double kTwoPi = 2.0 * kPi;
    double r = std::fmod(angle + kPi, kTwoPi);
    if (r < 0.0) {
        r += kTwoPi;
        if (r == kTwoPi) r = 0.0;
    }
    return r - kPi;
}

template <typename Txy, typename Th>
BBX_NO_FMA static void wosac_kinematic_features_impl(
        const Txy* xp, const Txy* yp, const Th* hp,
        double* ls_p, double* la_p, double* dh_p, double* d2h_p,
        int64_t B, int64_t T, double seconds_per_step) {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double dt2 = seconds_per_step * seconds_per_step;
    at::parallel_for(0, B, 32, [&](int64_t b0, int64_t b1) {
        double stack_dhs[128];
        std::vector<double> heap_dhs;
        double* dhs = stack_dhs;
        if (T > 128) {
            heap_dhs.resize(static_cast<size_t>(T));
            dhs = heap_dhs.data();
        }
        for (int64_t b = b0; b < b1; ++b) {
            const int64_t off = b * T;
            const Txy* xr = xp + off;
            const Txy* yr = yp + off;
            const Th* hr = hp + off;
            double* lsr = ls_p + off;
            double* lar = la_p + off;
            double* dhr = dh_p + off;
            double* d2hr = d2h_p + off;

            if (T <= 2) {
                for (int64_t t = 0; t < T; ++t) {
                    lsr[t] = qnan; lar[t] = qnan; dhr[t] = qnan; d2hr[t] = qnan;
                }
                continue;
            }
            lsr[0] = qnan; lsr[T - 1] = qnan;
            dhr[0] = qnan; dhr[T - 1] = qnan;
            dhs[0] = qnan; dhs[T - 1] = qnan;
            for (int64_t t = 1; t < T - 1; ++t) {
                const Txy dxt = (xr[t + 1] - xr[t - 1]) / static_cast<Txy>(2);
                const Txy dyt = (yr[t + 1] - yr[t - 1]) / static_cast<Txy>(2);
                const double dx = static_cast<double>(dxt);
                const double dy = static_cast<double>(dyt);
                lsr[t] = std::sqrt(dx * dx + dy * dy) / seconds_per_step;

                const Th dht = (hr[t + 1] - hr[t - 1]) / static_cast<Th>(2);
                const double dh_step = bbx_wrap_angle_py(static_cast<double>(dht) * 2.0) / 2.0;
                dhs[t] = dh_step;
                dhr[t] = dh_step / seconds_per_step;
            }

            if (T <= 4) {
                for (int64_t t = 0; t < T; ++t) {
                    lar[t] = qnan; d2hr[t] = qnan;
                }
                continue;
            }
            lar[0] = qnan; lar[1] = qnan; lar[T - 2] = qnan; lar[T - 1] = qnan;
            d2hr[0] = qnan; d2hr[1] = qnan; d2hr[T - 2] = qnan; d2hr[T - 1] = qnan;
            for (int64_t t = 2; t < T - 2; ++t) {
                lar[t] = ((lsr[t + 1] - lsr[t - 1]) / 2.0) / seconds_per_step;
                const double d2h_cd = (dhs[t + 1] - dhs[t - 1]) / 2.0;
                const double d2h_step = bbx_wrap_angle_py(d2h_cd * 2.0) / 2.0;
                d2hr[t] = d2h_step / dt2;
            }
        }
    });
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> wosac_kinematic_features_cpu(
        torch::Tensor x,
        torch::Tensor y,
        torch::Tensor heading,
        double seconds_per_step) {
    TORCH_CHECK(x.device().is_cpu() && y.device().is_cpu() && heading.device().is_cpu(),
                "wosac_kinematic_features_cpu expects CPU tensors");
    TORCH_CHECK(x.dim() >= 1 && y.sizes() == x.sizes() && heading.sizes() == x.sizes(),
                "wosac_kinematic_features_cpu expects matching >=1D tensors");
    auto xc = x.contiguous();
    auto yc = y.contiguous();
    auto hc = heading.contiguous();
    auto opts = torch::TensorOptions().dtype(torch::kFloat64);
    auto ls = torch::empty(xc.sizes(), opts);
    auto la = torch::empty(xc.sizes(), opts);
    auto dh = torch::empty(xc.sizes(), opts);
    auto d2h = torch::empty(xc.sizes(), opts);
    const int64_t T = xc.size(xc.dim() - 1);
    const int64_t total = xc.numel();
    if (total == 0 || T == 0) return {ls, la, dh, d2h};
    const int64_t B = total / T;

    const bool xy_f32 = (xc.scalar_type() == torch::kFloat32 && yc.scalar_type() == torch::kFloat32);
    const bool h_f32 = (hc.scalar_type() == torch::kFloat32);
    if (xy_f32 && h_f32) {
        wosac_kinematic_features_impl(
            xc.data_ptr<float>(), yc.data_ptr<float>(), hc.data_ptr<float>(),
            ls.data_ptr<double>(), la.data_ptr<double>(), dh.data_ptr<double>(), d2h.data_ptr<double>(),
            B, T, seconds_per_step);
    } else if (xy_f32) {
        auto hd = hc.to(torch::kFloat64).contiguous();
        wosac_kinematic_features_impl(
            xc.data_ptr<float>(), yc.data_ptr<float>(), hd.data_ptr<double>(),
            ls.data_ptr<double>(), la.data_ptr<double>(), dh.data_ptr<double>(), d2h.data_ptr<double>(),
            B, T, seconds_per_step);
    } else if (h_f32) {
        auto xd = xc.to(torch::kFloat64).contiguous();
        auto yd = yc.to(torch::kFloat64).contiguous();
        wosac_kinematic_features_impl(
            xd.data_ptr<double>(), yd.data_ptr<double>(), hc.data_ptr<float>(),
            ls.data_ptr<double>(), la.data_ptr<double>(), dh.data_ptr<double>(), d2h.data_ptr<double>(),
            B, T, seconds_per_step);
    } else {
        auto xd = xc.to(torch::kFloat64).contiguous();
        auto yd = yc.to(torch::kFloat64).contiguous();
        auto hd = hc.to(torch::kFloat64).contiguous();
        wosac_kinematic_features_impl(
            xd.data_ptr<double>(), yd.data_ptr<double>(), hd.data_ptr<double>(),
            ls.data_ptr<double>(), la.data_ptr<double>(), dh.data_ptr<double>(), d2h.data_ptr<double>(),
            B, T, seconds_per_step);
    }
    return {ls, la, dh, d2h};
}

// ============================================================================
// Multi-threaded In-Process WOSAC Utility Kernels (explicit std::thread num_workers)
// ============================================================================
bool wosac_check_identical_rollouts_cpu(
        torch::Tensor sim_x,
        torch::Tensor sim_y,
        torch::Tensor sim_heading,
        int64_t num_workers) {
    TORCH_CHECK(sim_x.device().is_cpu() && sim_y.device().is_cpu() && sim_heading.device().is_cpu(),
                "wosac_check_identical_rollouts_cpu expects CPU tensors");
    TORCH_CHECK(sim_x.dim() == 3 && sim_y.sizes() == sim_x.sizes() && sim_heading.sizes() == sim_x.sizes(),
                "wosac_check_identical_rollouts_cpu expects matching 3D (N, R, T) tensors");
    const int64_t N = sim_x.size(0);
    const int64_t R = sim_x.size(1);
    const int64_t T = sim_x.size(2);
    if (R <= 1 || N == 0 || T == 0) return true;
    // Fast path for broadcast stride-0 rollout views: check slice r=0 for NaN
    // (because NaN == NaN is false on the contiguous path).
    if (sim_x.stride(1) == 0 && sim_y.stride(1) == 0 && sim_heading.stride(1) == 0) {
        auto check_slice_no_nan = [](const torch::Tensor& t) -> bool {
            auto s0 = t.select(1, 0).contiguous();
            const int64_t n = s0.numel();
            if (s0.scalar_type() == torch::kFloat32) {
                const float* p = s0.data_ptr<float>();
                for (int64_t i = 0; i < n; ++i) {
                    if (std::isnan(p[i])) return false;
                }
                return true;
            }
            auto sd = s0.to(torch::kFloat64).contiguous();
            const double* p = sd.data_ptr<double>();
            for (int64_t i = 0; i < n; ++i) {
                if (std::isnan(p[i])) return false;
            }
            return true;
        };
        if (!check_slice_no_nan(sim_x)) return false;
        if (sim_y.data_ptr() != sim_x.data_ptr() || sim_y.strides() != sim_x.strides() ||
            sim_y.scalar_type() != sim_x.scalar_type()) {
            if (!check_slice_no_nan(sim_y)) return false;
        }
        if (sim_heading.data_ptr() != sim_x.data_ptr() || sim_heading.strides() != sim_x.strides() ||
            sim_heading.scalar_type() != sim_x.scalar_type()) {
            if (!check_slice_no_nan(sim_heading)) return false;
        }
        return true;
    }

    const bool same_abc = (sim_x.data_ptr() == sim_y.data_ptr() && sim_x.data_ptr() == sim_heading.data_ptr() &&
                           sim_x.strides() == sim_y.strides() && sim_x.strides() == sim_heading.strides() &&
                           sim_x.scalar_type() == sim_y.scalar_type() &&
                           sim_x.scalar_type() == sim_heading.scalar_type());
    if (same_abc) {
        auto xc = sim_x.contiguous();
        const int64_t RT = R * T;
        if (xc.scalar_type() == torch::kFloat32) {
            const float* xp = xc.data_ptr<float>();
            if (!(xp[T] == xp[0] && xp[T + T - 1] == xp[T - 1])) return false;
            std::atomic<bool> all_eq{true};
            bbx_parallel_for_chunks(N, num_workers, 64, [&](int64_t a0, int64_t a1, int64_t) {
                for (int64_t a = a0; a < a1; ++a) {
                    if (!all_eq.load(std::memory_order_relaxed)) return;
                    const float* x0 = xp + a * RT;
                    for (int64_t r = 1; r < R; ++r) {
                        const float* xr = x0 + r * T;
                        for (int64_t t = 0; t < T; ++t) {
                            if (!(xr[t] == x0[t])) {
                                all_eq.store(false, std::memory_order_relaxed);
                                return;
                            }
                        }
                    }
                }
            });
            return all_eq.load(std::memory_order_relaxed);
        }
        auto xd = xc.to(torch::kFloat64).contiguous();
        const double* xp = xd.data_ptr<double>();
        if (!(xp[T] == xp[0] && xp[T + T - 1] == xp[T - 1])) return false;
        std::atomic<bool> all_eq{true};
        bbx_parallel_for_chunks(N, num_workers, 64, [&](int64_t a0, int64_t a1, int64_t) {
            for (int64_t a = a0; a < a1; ++a) {
                if (!all_eq.load(std::memory_order_relaxed)) return;
                const double* x0 = xp + a * RT;
                for (int64_t r = 1; r < R; ++r) {
                    const double* xr = x0 + r * T;
                    for (int64_t t = 0; t < T; ++t) {
                        if (!(xr[t] == x0[t])) {
                            all_eq.store(false, std::memory_order_relaxed);
                            return;
                        }
                    }
                }
            }
        });
        return all_eq.load(std::memory_order_relaxed);
    }

    auto xc = sim_x.contiguous();
    auto yc = sim_y.contiguous();
    auto hc = sim_heading.contiguous();
    if (xc.scalar_type() != torch::kFloat32 || yc.scalar_type() != torch::kFloat32 ||
        hc.scalar_type() != torch::kFloat32) {
        xc = xc.to(torch::kFloat64).contiguous();
        yc = yc.to(torch::kFloat64).contiguous();
        hc = hc.to(torch::kFloat64).contiguous();
        const double* xp = xc.data_ptr<double>();
        const double* yp = yc.data_ptr<double>();
        const double* hp = hc.data_ptr<double>();
        const int64_t RT = R * T;
        if (!(xp[T] == xp[0] && xp[T + T - 1] == xp[T - 1])) return false;
        std::atomic<bool> all_eq{true};
        bbx_parallel_for_chunks(N, num_workers, 64, [&](int64_t a0, int64_t a1, int64_t) {
            for (int64_t a = a0; a < a1; ++a) {
                if (!all_eq.load(std::memory_order_relaxed)) return;
                const double* x0 = xp + a * RT;
                const double* y0 = yp + a * RT;
                const double* h0 = hp + a * RT;
                for (int64_t r = 1; r < R; ++r) {
                    const double* xr = x0 + r * T;
                    const double* yr = y0 + r * T;
                    const double* hr = h0 + r * T;
                    for (int64_t t = 0; t < T; ++t) {
                        if (!(xr[t] == x0[t] && yr[t] == y0[t] && hr[t] == h0[t])) {
                            all_eq.store(false, std::memory_order_relaxed);
                            return;
                        }
                    }
                }
            }
        });
        return all_eq.load(std::memory_order_relaxed);
    }

    const float* xp = xc.data_ptr<float>();
    const float* yp = yc.data_ptr<float>();
    const float* hp = hc.data_ptr<float>();
    const int64_t RT = R * T;
    if (!(xp[T] == xp[0] && xp[T + T - 1] == xp[T - 1])) return false;
    std::atomic<bool> all_eq{true};
    bbx_parallel_for_chunks(N, num_workers, 64, [&](int64_t a0, int64_t a1, int64_t) {
        for (int64_t a = a0; a < a1; ++a) {
            if (!all_eq.load(std::memory_order_relaxed)) return;
            const float* x0 = xp + a * RT;
            const float* y0 = yp + a * RT;
            const float* h0 = hp + a * RT;
            for (int64_t r = 1; r < R; ++r) {
                const float* xr = x0 + r * T;
                const float* yr = y0 + r * T;
                const float* hr = h0 + r * T;
                for (int64_t t = 0; t < T; ++t) {
                    if (!(xr[t] == x0[t] && yr[t] == y0[t] && hr[t] == h0[t])) {
                        all_eq.store(false, std::memory_order_relaxed);
                        return;
                    }
                }
            }
        }
    });
    return all_eq.load(std::memory_order_relaxed);
}

template <typename TGt>
static int64_t wosac_apply_sim_valid_mask_impl(
        TGt* gt_p, const uint8_t* sv_p, int64_t N, int64_t R, int64_t T, int64_t num_workers) {
    std::atomic<int64_t> excluded{0};
    const int64_t RT = R * T;
    bbx_parallel_for_chunks(N, num_workers, 64, [&](int64_t a0, int64_t a1, int64_t) {
        int64_t local_ex = 0;
        for (int64_t a = a0; a < a1; ++a) {
            TGt* gr = gt_p + a * T;
            const uint8_t* sr = sv_p + a * RT;
            for (int64_t t = 0; t < T; ++t) {
                if (gr[t] == static_cast<TGt>(0)) continue;
                bool all_v = true;
                for (int64_t r = 0; r < R; ++r) {
                    if (sr[r * T + t] == 0u) {
                        all_v = false;
                        break;
                    }
                }
                if (!all_v) {
                    gr[t] = static_cast<TGt>(0);
                    ++local_ex;
                }
            }
        }
        if (local_ex > 0) {
            excluded.fetch_add(local_ex, std::memory_order_relaxed);
        }
    });
    return excluded.load(std::memory_order_relaxed);
}

int64_t wosac_apply_sim_valid_mask_cpu(
        torch::Tensor gt_valid,
        torch::Tensor sim_valid,
        int64_t num_workers) {
    TORCH_CHECK(gt_valid.device().is_cpu() && sim_valid.device().is_cpu(),
                "wosac_apply_sim_valid_mask_cpu expects CPU tensors");
    TORCH_CHECK(gt_valid.is_contiguous(),
                "wosac_apply_sim_valid_mask_cpu expects contiguous gt_valid for in-place masking");
    TORCH_CHECK(gt_valid.dim() == 3 && sim_valid.dim() == 3,
                "gt_valid and sim_valid must be 3D tensors");
    const int64_t N = sim_valid.size(0);
    const int64_t R = sim_valid.size(1);
    const int64_t T = sim_valid.size(2);
    TORCH_CHECK(gt_valid.size(0) == N && gt_valid.size(1) == 1 && gt_valid.size(2) == T,
                "gt_valid must have shape (N, 1, T) matching sim_valid (N, R, T)");
    if (N == 0 || T == 0 || R == 0) return 0;

    auto sv_c = (sim_valid.scalar_type() == torch::kBool || sim_valid.scalar_type() == torch::kUInt8)
        ? sim_valid.contiguous()
        : sim_valid.to(torch::kBool).contiguous();
    const uint8_t* sv_p = reinterpret_cast<const uint8_t*>(sv_c.data_ptr());

    switch (gt_valid.scalar_type()) {
        case torch::kBool:
            return wosac_apply_sim_valid_mask_impl(
                reinterpret_cast<uint8_t*>(gt_valid.data_ptr<bool>()), sv_p, N, R, T, num_workers);
        case torch::kUInt8:
            return wosac_apply_sim_valid_mask_impl(gt_valid.data_ptr<uint8_t>(), sv_p, N, R, T, num_workers);
        case torch::kInt8:
            return wosac_apply_sim_valid_mask_impl(gt_valid.data_ptr<int8_t>(), sv_p, N, R, T, num_workers);
        case torch::kInt32:
            return wosac_apply_sim_valid_mask_impl(gt_valid.data_ptr<int32_t>(), sv_p, N, R, T, num_workers);
        case torch::kInt64:
            return wosac_apply_sim_valid_mask_impl(gt_valid.data_ptr<int64_t>(), sv_p, N, R, T, num_workers);
        case torch::kFloat32:
            return wosac_apply_sim_valid_mask_impl(gt_valid.data_ptr<float>(), sv_p, N, R, T, num_workers);
        case torch::kFloat64:
            return wosac_apply_sim_valid_mask_impl(gt_valid.data_ptr<double>(), sv_p, N, R, T, num_workers);
        default:
            TORCH_CHECK(false, "wosac_apply_sim_valid_mask_cpu unsupported gt_valid dtype: ", gt_valid.scalar_type());
    }
}

static double bbx_pairwise_sum_f64(const double* a, int64_t n) {
    if (n <= 8) {
        double s = 0.0;
        for (int64_t i = 0; i < n; ++i) s += a[i];
        return s;
    }
    const int64_t mid = n / 2;
    return bbx_pairwise_sum_f64(a, mid) + bbx_pairwise_sum_f64(a + mid, n - mid);
}

template <typename TSim, typename TRef>
BBX_NO_FMA static void wosac_disp_error_mt_impl(
        const TSim* sx_p, const TSim* sy_p,
        const TRef* rx_p, const TRef* ry_p,
        const bool* rv_p, const int64_t* ev_p,
        double* ade_p, double* min_p,
        int64_t E, int64_t R_full, int64_t R_use, int64_t T, int64_t num_workers) {
    bbx_parallel_for_chunks(E, num_workers, 32, [&](int64_t e0, int64_t e1, int64_t) {
        std::vector<double> disp_buf(static_cast<size_t>(T));
        std::vector<double> ade_r(static_cast<size_t>(R_use));
        for (int64_t e = e0; e < e1; ++e) {
            const int64_t orig_n = ev_p[e];
            const TRef* rx = rx_p + orig_n * T;
            const TRef* ry = ry_p + orig_n * T;
            const bool* rv = rv_p + orig_n * T;
            int64_t vcnt = 0;
            for (int64_t t = 0; t < T; ++t) vcnt += rv[t] ? 1 : 0;
            const double denom = static_cast<double>(vcnt > 1 ? vcnt : 1);

            double best_ade = std::numeric_limits<double>::infinity();
            bool any_nan = false;
            for (int64_t r = 0; r < R_use; ++r) {
                const int64_t soff = (orig_n * R_full + r) * T;
                const TSim* sx = sx_p + soff;
                const TSim* sy = sy_p + soff;
                for (int64_t t = 0; t < T; ++t) {
                    if (rv[t]) {
                        const double dx = static_cast<double>(sx[t]) - static_cast<double>(rx[t]);
                        const double dy = static_cast<double>(sy[t]) - static_cast<double>(ry[t]);
                        disp_buf[t] = std::hypot(dx, dy);
                    } else {
                        disp_buf[t] = 0.0;
                    }
                }
                const double a = bbx_pairwise_sum_f64(disp_buf.data(), T) / denom;
                ade_r[r] = a;
                if (std::isnan(a)) {
                    any_nan = true;
                } else if (!any_nan && a < best_ade) {
                    best_ade = a;
                }
            }
            ade_p[e] = bbx_pairwise_sum_f64(ade_r.data(), R_use) / static_cast<double>(R_use);
            min_p[e] = any_nan ? std::numeric_limits<double>::quiet_NaN() : best_ade;
        }
    });
}

BBX_NO_FMA std::tuple<torch::Tensor, torch::Tensor> wosac_displacement_error_mt_cpu(
        torch::Tensor sim_x,
        torch::Tensor sim_y,
        torch::Tensor ref_x,
        torch::Tensor ref_y,
        torch::Tensor ref_valid,
        torch::Tensor eval_indices,
        int64_t R_use,
        int64_t num_workers) {
    TORCH_CHECK(sim_x.device().is_cpu() && sim_y.device().is_cpu() &&
                ref_x.device().is_cpu() && ref_y.device().is_cpu() &&
                ref_valid.device().is_cpu() && eval_indices.device().is_cpu(),
                "wosac_displacement_error_mt_cpu expects CPU tensors");
    const bool sim_f32 = (sim_x.scalar_type() == torch::kFloat32 && sim_y.scalar_type() == torch::kFloat32);
    const bool ref_f32 = (ref_x.scalar_type() == torch::kFloat32 && ref_y.scalar_type() == torch::kFloat32);
    auto sx_c = sim_f32 ? sim_x.contiguous() : sim_x.to(torch::kFloat64).contiguous();
    auto sy_c = sim_f32 ? sim_y.contiguous() : sim_y.to(torch::kFloat64).contiguous();
    auto rx_c = ref_f32 ? ref_x.contiguous() : ref_x.to(torch::kFloat64).contiguous();
    auto ry_c = ref_f32 ? ref_y.contiguous() : ref_y.to(torch::kFloat64).contiguous();
    auto rv_c = ref_valid.to(torch::kBool).contiguous();
    auto ev_c = eval_indices.to(torch::kInt64).contiguous();

    TORCH_CHECK(sx_c.dim() == 3 && sy_c.sizes() == sx_c.sizes(),
                "sim_x and sim_y must be 3D tensors with identical shape (N, R, T)");
    const int64_t N = sx_c.size(0);
    const int64_t R_full = sx_c.size(1);
    const int64_t T = sx_c.size(2);
    auto check_ref_shape = [&](const torch::Tensor& t, const char* name) {
        const bool ok = (t.dim() == 3 && t.size(0) == N && t.size(1) == 1 && t.size(2) == T) ||
                        (t.dim() == 2 && t.size(0) == N && t.size(1) == T);
        TORCH_CHECK(ok, name, " must have shape (N, 1, T) or (N, T)");
    };
    check_ref_shape(rx_c, "ref_x");
    check_ref_shape(ry_c, "ref_y");
    check_ref_shape(rv_c, "ref_valid");
    TORCH_CHECK(ev_c.dim() == 1, "eval_indices must be 1D");
    const int64_t E = ev_c.size(0);
    TORCH_CHECK(R_use >= 1 && R_use <= R_full, "Invalid R_use");
    const int64_t* ev_p = ev_c.data_ptr<int64_t>();
    for (int64_t e = 0; e < E; ++e) {
        TORCH_CHECK(ev_p[e] >= 0 && ev_p[e] < N, "eval_indices out of bounds");
    }

    auto opts = torch::TensorOptions().dtype(torch::kFloat64);
    auto ade_out = torch::empty({E}, opts);
    auto min_ade_out = torch::empty({E}, opts);
    if (E == 0) return {ade_out, min_ade_out};

    const bool* rv_p = rv_c.data_ptr<bool>();
    double* ade_p = ade_out.data_ptr<double>();
    double* min_p = min_ade_out.data_ptr<double>();

    if (sim_f32 && ref_f32) {
        wosac_disp_error_mt_impl(
            sx_c.data_ptr<float>(), sy_c.data_ptr<float>(),
            rx_c.data_ptr<float>(), ry_c.data_ptr<float>(),
            rv_p, ev_p, ade_p, min_p, E, R_full, R_use, T, num_workers);
    } else if (sim_f32) {
        wosac_disp_error_mt_impl(
            sx_c.data_ptr<float>(), sy_c.data_ptr<float>(),
            rx_c.data_ptr<double>(), ry_c.data_ptr<double>(),
            rv_p, ev_p, ade_p, min_p, E, R_full, R_use, T, num_workers);
    } else if (ref_f32) {
        wosac_disp_error_mt_impl(
            sx_c.data_ptr<double>(), sy_c.data_ptr<double>(),
            rx_c.data_ptr<float>(), ry_c.data_ptr<float>(),
            rv_p, ev_p, ade_p, min_p, E, R_full, R_use, T, num_workers);
    } else {
        wosac_disp_error_mt_impl(
            sx_c.data_ptr<double>(), sy_c.data_ptr<double>(),
            rx_c.data_ptr<double>(), ry_c.data_ptr<double>(),
            rv_p, ev_p, ade_p, min_p, E, R_full, R_use, T, num_workers);
    }
    return {ade_out, min_ade_out};
}

template <typename Txy, typename Th>
BBX_NO_FMA static void wosac_kinematic_features_mt_impl(
        const Txy* xp, const Txy* yp, const Th* hp,
        const int64_t* ev_p,
        double* ls_p, double* la_p, double* dh_p, double* d2h_p,
        int64_t E, int64_t R_full, int64_t R_h_full, int64_t R_use, int64_t R_h_use, int64_t T,
        double seconds_per_step, int64_t num_workers) {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double dt2 = seconds_per_step * seconds_per_step;
    bbx_parallel_for_chunks(E, num_workers, 32, [&](int64_t e0, int64_t e1, int64_t) {
        double stack_dhs[128];
        std::vector<double> heap_dhs;
        double* dhs = stack_dhs;
        if (T > 128) {
            heap_dhs.resize(static_cast<size_t>(T));
            dhs = heap_dhs.data();
        }
        for (int64_t e = e0; e < e1; ++e) {
            const int64_t orig_n = ev_p[e];
            for (int64_t r = 0; r < R_use; ++r) {
                const int64_t src_off = (orig_n * R_full + r) * T;
                const int64_t dst_off = (e * R_use + r) * T;
                const Txy* xr = xp + src_off;
                const Txy* yr = yp + src_off;
                double* lsr = ls_p + dst_off;
                double* lar = la_p + dst_off;
                const bool do_h = (r < R_h_use);
                const Th* hr = do_h ? (hp + (orig_n * R_h_full + ((R_h_full == 1) ? 0 : r)) * T) : nullptr;
                double* dhr = do_h ? (dh_p + (e * R_h_use + r) * T) : nullptr;
                double* d2hr = do_h ? (d2h_p + (e * R_h_use + r) * T) : nullptr;

                if (T <= 2) {
                    for (int64_t t = 0; t < T; ++t) {
                        lsr[t] = qnan; lar[t] = qnan;
                        if (do_h) { dhr[t] = qnan; d2hr[t] = qnan; }
                    }
                    continue;
                }
                lsr[0] = qnan; lsr[T - 1] = qnan;
                if (do_h) {
                    dhr[0] = qnan; dhr[T - 1] = qnan;
                    dhs[0] = qnan; dhs[T - 1] = qnan;
                }
                for (int64_t t = 1; t < T - 1; ++t) {
                    const Txy dxt = (xr[t + 1] - xr[t - 1]) / static_cast<Txy>(2);
                    const Txy dyt = (yr[t + 1] - yr[t - 1]) / static_cast<Txy>(2);
                    const double dx = static_cast<double>(dxt);
                    const double dy = static_cast<double>(dyt);
                    lsr[t] = std::sqrt(dx * dx + dy * dy) / seconds_per_step;

                    if (do_h) {
                        const Th dht = (hr[t + 1] - hr[t - 1]) / static_cast<Th>(2);
                        const double dh_step = bbx_wrap_angle_py(static_cast<double>(dht) * 2.0) / 2.0;
                        dhs[t] = dh_step;
                        dhr[t] = dh_step / seconds_per_step;
                    }
                }

                if (T <= 4) {
                    for (int64_t t = 0; t < T; ++t) {
                        lar[t] = qnan;
                        if (do_h) d2hr[t] = qnan;
                    }
                    continue;
                }
                lar[0] = qnan; lar[1] = qnan; lar[T - 2] = qnan; lar[T - 1] = qnan;
                if (do_h) {
                    d2hr[0] = qnan; d2hr[1] = qnan; d2hr[T - 2] = qnan; d2hr[T - 1] = qnan;
                }
                for (int64_t t = 2; t < T - 2; ++t) {
                    lar[t] = ((lsr[t + 1] - lsr[t - 1]) / 2.0) / seconds_per_step;
                    if (do_h) {
                        const double d2h_cd = (dhs[t + 1] - dhs[t - 1]) / 2.0;
                        const double d2h_step = bbx_wrap_angle_py(d2h_cd * 2.0) / 2.0;
                        d2hr[t] = d2h_step / dt2;
                    }
                }
            }
        }
    });
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> wosac_kinematic_features_mt_cpu(
        torch::Tensor x,
        torch::Tensor y,
        torch::Tensor heading,
        torch::Tensor eval_indices,
        int64_t R_use,
        double seconds_per_step,
        int64_t num_workers) {
    TORCH_CHECK(x.device().is_cpu() && y.device().is_cpu() && heading.device().is_cpu() &&
                eval_indices.device().is_cpu(),
                "wosac_kinematic_features_mt_cpu expects CPU tensors");
    TORCH_CHECK(x.dim() == 3 && y.sizes() == x.sizes() &&
                heading.dim() == 3 && heading.size(0) == x.size(0) && heading.size(2) == x.size(2) &&
                (heading.size(1) == x.size(1) || heading.size(1) == 1),
                "wosac_kinematic_features_mt_cpu expects (N, R, T) x/y and (N, R, T) or (N, 1, T) heading");
    TORCH_CHECK(eval_indices.dim() == 1, "eval_indices must be 1D");
    auto xc = x.contiguous();
    auto yc = y.contiguous();
    auto hc = heading.contiguous();
    auto ev_c = eval_indices.to(torch::kInt64).contiguous();

    const int64_t N = xc.size(0);
    const int64_t R_full = xc.size(1);
    const int64_t R_h_full = hc.size(1);
    const int64_t T = xc.size(2);
    const int64_t E = ev_c.size(0);
    TORCH_CHECK(R_use >= 1 && R_use <= R_full, "Invalid R_use");
    const int64_t R_h_use = (R_h_full == 1) ? 1 : R_use;
    const int64_t* ev_p = ev_c.data_ptr<int64_t>();
    for (int64_t e = 0; e < E; ++e) {
        TORCH_CHECK(ev_p[e] >= 0 && ev_p[e] < N, "eval_indices out of bounds");
    }

    auto opts = torch::TensorOptions().dtype(torch::kFloat64);
    auto ls = torch::empty({E, R_use, T}, opts);
    auto la = torch::empty({E, R_use, T}, opts);
    auto dh = torch::empty({E, R_h_use, T}, opts);
    auto d2h = torch::empty({E, R_h_use, T}, opts);
    if (E == 0 || T == 0) return {ls, la, dh, d2h};
    const bool xy_f32 = (xc.scalar_type() == torch::kFloat32 && yc.scalar_type() == torch::kFloat32);
    const bool h_f32 = (hc.scalar_type() == torch::kFloat32);
    if (xy_f32 && h_f32) {
        wosac_kinematic_features_mt_impl(
            xc.data_ptr<float>(), yc.data_ptr<float>(), hc.data_ptr<float>(), ev_p,
            ls.data_ptr<double>(), la.data_ptr<double>(), dh.data_ptr<double>(), d2h.data_ptr<double>(),
            E, R_full, R_h_full, R_use, R_h_use, T, seconds_per_step, num_workers);
    } else if (xy_f32) {
        auto hd = hc.to(torch::kFloat64).contiguous();
        wosac_kinematic_features_mt_impl(
            xc.data_ptr<float>(), yc.data_ptr<float>(), hd.data_ptr<double>(), ev_p,
            ls.data_ptr<double>(), la.data_ptr<double>(), dh.data_ptr<double>(), d2h.data_ptr<double>(),
            E, R_full, R_h_full, R_use, R_h_use, T, seconds_per_step, num_workers);
    } else if (h_f32) {
        auto xd = xc.to(torch::kFloat64).contiguous();
        auto yd = yc.to(torch::kFloat64).contiguous();
        wosac_kinematic_features_mt_impl(
            xd.data_ptr<double>(), yd.data_ptr<double>(), hc.data_ptr<float>(), ev_p,
            ls.data_ptr<double>(), la.data_ptr<double>(), dh.data_ptr<double>(), d2h.data_ptr<double>(),
            E, R_full, R_h_full, R_use, R_h_use, T, seconds_per_step, num_workers);
    } else {
        auto xd = xc.to(torch::kFloat64).contiguous();
        auto yd = yc.to(torch::kFloat64).contiguous();
        auto hd = hc.to(torch::kFloat64).contiguous();
        wosac_kinematic_features_mt_impl(
            xd.data_ptr<double>(), yd.data_ptr<double>(), hd.data_ptr<double>(), ev_p,
            ls.data_ptr<double>(), la.data_ptr<double>(), dh.data_ptr<double>(), d2h.data_ptr<double>(),
            E, R_full, R_h_full, R_use, R_h_use, T, seconds_per_step, num_workers);
    }
    return {ls, la, dh, d2h};
}

template <typename TLog, typename TSim>
BBX_NO_FMA static void wosac_histogram_ll_timeseries_mt_impl(
        const TLog* log_p,
        const TSim* sim_p,
        double* out_p,
        int64_t A, int64_t R_stored, int64_t R_effective, int64_t T,
        double min_val, double max_val,
        int64_t num_bins, double additive_smoothing,
        bool treat_timesteps_independently,
        int64_t num_workers) {
    std::vector<double> edges(static_cast<size_t>(num_bins) + 1);
    edges[0] = min_val;
    const bool valid_range = (num_bins > 1 && max_val > min_val);
    const double step = valid_range ? ((max_val - min_val) / static_cast<double>(num_bins)) : 0.0;
    const double inv_step = (valid_range && step > 0.0) ? (1.0 / step) : 0.0;
    if (num_bins > 1) {
        for (int64_t b = 1; b < num_bins; ++b) {
            edges[b] = static_cast<double>(b) * step + min_val;
        }
    }
    edges[num_bins] = max_val;
    const double* ep = edges.data();
    const double smooth_total = static_cast<double>(num_bins) * additive_smoothing;
    const int64_t last_bin = num_bins - 1;

    auto find_bin = [=](double v) -> int64_t {
        if (!valid_range) return last_bin;
        const double vc = (v < min_val) ? min_val : ((v > max_val) ? max_val : v);
        int64_t b = static_cast<int64_t>((vc - min_val) * inv_step);
        if (b < 0) b = 0;
        else if (b > last_bin) b = last_bin;
        while (b < last_bin && vc >= ep[b + 1]) ++b;
        while (b > 0 && vc < ep[b]) --b;
        return b;
    };

    const bool broadcast_det = (R_stored == 1 && R_effective > 1);
    const int64_t RT = R_stored * T;

    if (broadcast_det) {
        if (treat_timesteps_independently) {
            bbx_parallel_for_chunks(A, num_workers, 32, [&](int64_t a0, int64_t a1, int64_t) {
                int64_t stack_counts[64];
                double stack_logp[64];
                std::vector<int64_t> heap_counts;
                std::vector<double> heap_logp;
                int64_t* counts = stack_counts;
                double* logp = stack_logp;
                if (num_bins > 64) {
                    heap_counts.resize(static_cast<size_t>(num_bins));
                    heap_logp.resize(static_cast<size_t>(num_bins));
                    counts = heap_counts.data();
                    logp = heap_logp.data();
                }
                for (int64_t a = a0; a < a1; ++a) {
                    std::memset(counts, 0, static_cast<size_t>(num_bins) * sizeof(int64_t));
                    const TSim* sp = sim_p + a * T;
                    int64_t valid_cnt = 0;
                    for (int64_t t = 0; t < T; ++t) {
                        const double sv = static_cast<double>(sp[t]);
                        if (std::isnan(sv)) continue;
                        counts[find_bin(sv)]++;
                        ++valid_cnt;
                    }
                    const double denom = static_cast<double>(valid_cnt * R_effective) + smooth_total;
                    for (int64_t b = 0; b < num_bins; ++b) {
                        logp[b] = std::log((static_cast<double>(counts[b] * R_effective) + additive_smoothing) / denom);
                    }
                    const TLog* lp = log_p + a * T;
                    double* op = out_p + a * T;
                    for (int64_t t = 0; t < T; ++t) {
                        const double lv = static_cast<double>(lp[t]);
                        const int64_t lb = std::isnan(lv) ? last_bin : find_bin(lv);
                        op[t] = logp[lb];
                    }
                }
            });
        } else {
            const double denom_valid = static_cast<double>(R_effective) + smooth_total;
            const double log_p_match = std::log((static_cast<double>(R_effective) + additive_smoothing) / denom_valid);
            const double log_p_miss = std::log(additive_smoothing / denom_valid);
            const double log_p_nan = std::log(additive_smoothing / smooth_total);
            bbx_parallel_for_chunks(A, num_workers, 64, [&](int64_t a0, int64_t a1, int64_t) {
                for (int64_t a = a0; a < a1; ++a) {
                    const TSim* sp = sim_p + a * T;
                    const TLog* lp = log_p + a * T;
                    double* op = out_p + a * T;
                    for (int64_t t = 0; t < T; ++t) {
                        const double sv = static_cast<double>(sp[t]);
                        if (std::isnan(sv)) {
                            op[t] = log_p_nan;
                        } else {
                            const double lv = static_cast<double>(lp[t]);
                            const int64_t lb = std::isnan(lv) ? last_bin : find_bin(lv);
                            const int64_t sb = find_bin(sv);
                            op[t] = (lb == sb) ? log_p_match : log_p_miss;
                        }
                    }
                }
            });
        }
        return;
    }

    if (treat_timesteps_independently) {
        bbx_parallel_for_chunks(A, num_workers, 32, [&](int64_t a0, int64_t a1, int64_t) {
            int64_t stack_counts[64];
            double stack_logp[64];
            std::vector<int64_t> heap_counts;
            std::vector<double> heap_logp;
            int64_t* counts = stack_counts;
            double* logp = stack_logp;
            if (num_bins > 64) {
                heap_counts.resize(static_cast<size_t>(num_bins));
                heap_logp.resize(static_cast<size_t>(num_bins));
                counts = heap_counts.data();
                logp = heap_logp.data();
            }
            for (int64_t a = a0; a < a1; ++a) {
                std::memset(counts, 0, static_cast<size_t>(num_bins) * sizeof(int64_t));
                const TSim* sp = sim_p + a * RT;
                int64_t valid_cnt = 0;
                for (int64_t idx = 0; idx < RT; ++idx) {
                    const double sv = static_cast<double>(sp[idx]);
                    if (std::isnan(sv)) continue;
                    counts[find_bin(sv)]++;
                    ++valid_cnt;
                }
                const double denom = static_cast<double>(valid_cnt) + smooth_total;
                for (int64_t b = 0; b < num_bins; ++b) {
                    logp[b] = std::log((static_cast<double>(counts[b]) + additive_smoothing) / denom);
                }
                const TLog* lp = log_p + a * T;
                double* op = out_p + a * T;
                for (int64_t t = 0; t < T; ++t) {
                    const double lv = static_cast<double>(lp[t]);
                    const int64_t lb = std::isnan(lv) ? last_bin : find_bin(lv);
                    op[t] = logp[lb];
                }
            }
        });
    } else {
        bbx_parallel_for_chunks(A, num_workers, 32, [&](int64_t a0, int64_t a1, int64_t) {
            for (int64_t a = a0; a < a1; ++a) {
                const TSim* sp = sim_p + a * RT;
                const TLog* lp = log_p + a * T;
                double* op = out_p + a * T;
                for (int64_t t = 0; t < T; ++t) {
                    const double lv = static_cast<double>(lp[t]);
                    const int64_t lb = std::isnan(lv) ? last_bin : find_bin(lv);
                    int64_t match_cnt = 0;
                    int64_t valid_cnt = 0;
                    if (!valid_range) {
                        for (int64_t r = 0; r < R_stored; ++r) {
                            const double sv = static_cast<double>(sp[r * T + t]);
                            if (!std::isnan(sv)) {
                                ++valid_cnt;
                                ++match_cnt;
                            }
                        }
                    } else if (lb == 0) {
                        const double hi = ep[1];
                        for (int64_t r = 0; r < R_stored; ++r) {
                            const double sv = static_cast<double>(sp[r * T + t]);
                            if (std::isnan(sv)) continue;
                            ++valid_cnt;
                            if (sv < hi) ++match_cnt;
                        }
                    } else if (lb == last_bin) {
                        const double lo = ep[last_bin];
                        for (int64_t r = 0; r < R_stored; ++r) {
                            const double sv = static_cast<double>(sp[r * T + t]);
                            if (std::isnan(sv)) continue;
                            ++valid_cnt;
                            if (sv >= lo) ++match_cnt;
                        }
                    } else {
                        const double lo = ep[lb];
                        const double hi = ep[lb + 1];
                        for (int64_t r = 0; r < R_stored; ++r) {
                            const double sv = static_cast<double>(sp[r * T + t]);
                            if (std::isnan(sv)) continue;
                            ++valid_cnt;
                            if (sv >= lo && sv < hi) ++match_cnt;
                        }
                    }
                    const double denom = static_cast<double>(valid_cnt) + smooth_total;
                    op[t] = std::log((static_cast<double>(match_cnt) + additive_smoothing) / denom);
                }
            }
        });
    }
}

torch::Tensor wosac_histogram_ll_timeseries_mt_cpu(
        torch::Tensor log_values,
        torch::Tensor sim_values,
        int64_t R_effective,
        double min_val,
        double max_val,
        int64_t num_bins,
        double additive_smoothing,
        bool treat_timesteps_independently,
        int64_t num_workers) {
    TORCH_CHECK(log_values.device().is_cpu() && sim_values.device().is_cpu(),
                "wosac_histogram_ll_timeseries_mt_cpu expects CPU tensors");
    TORCH_CHECK(log_values.dim() == 3 && sim_values.dim() == 3,
                "log_values and sim_values must be 3D tensors");
    TORCH_CHECK(log_values.size(1) == 1, "log_values must have shape (A, 1, T)");
    const int64_t A = sim_values.size(0);
    const int64_t R_stored = sim_values.size(1);
    const int64_t T = sim_values.size(2);
    TORCH_CHECK(log_values.size(0) == A && log_values.size(2) == T,
                "log_values and sim_values shape mismatch");
    TORCH_CHECK(num_bins >= 1, "num_bins must be >= 1");
    TORCH_CHECK(R_effective == R_stored || (R_stored == 1 && R_effective >= 1),
                "R_effective must equal R_stored or R_stored must be 1");

    auto lc = log_values.contiguous();
    auto sc = sim_values.contiguous();
    auto out = torch::empty({A, T}, torch::TensorOptions().dtype(torch::kFloat64));
    if (A == 0 || T == 0) return out;

    const auto lt = lc.scalar_type();
    const auto st = sc.scalar_type();
    TORCH_CHECK((lt == torch::kFloat32 || lt == torch::kFloat64) &&
                (st == torch::kFloat32 || st == torch::kFloat64),
                "wosac_histogram_ll_timeseries_mt_cpu expects float32 or float64 tensors");

    double* out_p = out.data_ptr<double>();
    if (lt == torch::kFloat32 && st == torch::kFloat32) {
        wosac_histogram_ll_timeseries_mt_impl(
            lc.data_ptr<float>(), sc.data_ptr<float>(), out_p,
            A, R_stored, R_effective, T, min_val, max_val, num_bins,
            additive_smoothing, treat_timesteps_independently, num_workers);
    } else if (lt == torch::kFloat64 && st == torch::kFloat64) {
        wosac_histogram_ll_timeseries_mt_impl(
            lc.data_ptr<double>(), sc.data_ptr<double>(), out_p,
            A, R_stored, R_effective, T, min_val, max_val, num_bins,
            additive_smoothing, treat_timesteps_independently, num_workers);
    } else if (lt == torch::kFloat32 && st == torch::kFloat64) {
        wosac_histogram_ll_timeseries_mt_impl(
            lc.data_ptr<float>(), sc.data_ptr<double>(), out_p,
            A, R_stored, R_effective, T, min_val, max_val, num_bins,
            additive_smoothing, treat_timesteps_independently, num_workers);
    } else {
        wosac_histogram_ll_timeseries_mt_impl(
            lc.data_ptr<double>(), sc.data_ptr<float>(), out_p,
            A, R_stored, R_effective, T, min_val, max_val, num_bins,
            additive_smoothing, treat_timesteps_independently, num_workers);
    }
    return out;
}

// Fused histogram log-likelihood + validity-masked temporal mean into (A,) float64
// (eliminates 7x (E, T) float64 tensors and 7x NumPy _reduce_average_with_validity passes).
template <typename TLog, typename TSim>
BBX_NO_FMA static void wosac_histogram_ll_reduce_mt_impl(
        const TLog* log_p,
        const TSim* sim_p,
        const bool* val_p,
        double* out_p,
        int64_t A, int64_t R_stored, int64_t R_effective, int64_t T,
        double min_val, double max_val,
        int64_t num_bins, double additive_smoothing,
        bool treat_timesteps_independently,
        int64_t num_workers) {
    std::vector<double> edges(static_cast<size_t>(num_bins) + 1);
    edges[0] = min_val;
    const bool valid_range = (num_bins > 1 && max_val > min_val);
    const double step = valid_range ? ((max_val - min_val) / static_cast<double>(num_bins)) : 0.0;
    const double inv_step = (valid_range && step > 0.0) ? (1.0 / step) : 0.0;
    if (num_bins > 1) {
        for (int64_t b = 1; b < num_bins; ++b) {
            edges[b] = static_cast<double>(b) * step + min_val;
        }
    }
    edges[num_bins] = max_val;
    const double* ep = edges.data();
    const double smooth_total = static_cast<double>(num_bins) * additive_smoothing;
    const int64_t last_bin = num_bins - 1;
    const double qnan = std::numeric_limits<double>::quiet_NaN();

    auto find_bin = [=](double v) -> int64_t {
        if (!valid_range) return last_bin;
        const double vc = (v < min_val) ? min_val : ((v > max_val) ? max_val : v);
        int64_t b = static_cast<int64_t>((vc - min_val) * inv_step);
        if (b < 0) b = 0;
        else if (b > last_bin) b = last_bin;
        while (b < last_bin && vc >= ep[b + 1]) ++b;
        while (b > 0 && vc < ep[b]) --b;
        return b;
    };

    const bool broadcast_det = (R_stored == 1 && R_effective > 1);
    const int64_t RT = R_stored * T;

    if (broadcast_det) {
        if (treat_timesteps_independently) {
            bbx_parallel_for_chunks(A, num_workers, 32, [&](int64_t a0, int64_t a1, int64_t) {
                int64_t stack_counts[64];
                double stack_logp[64];
                double stack_ll[128];
                std::vector<int64_t> heap_counts;
                std::vector<double> heap_logp, heap_ll;
                int64_t* counts = stack_counts;
                double* logp = stack_logp;
                double* ll_buf = stack_ll;
                if (num_bins > 64) {
                    heap_counts.resize(static_cast<size_t>(num_bins));
                    heap_logp.resize(static_cast<size_t>(num_bins));
                    counts = heap_counts.data();
                    logp = heap_logp.data();
                }
                if (T > 128) {
                    heap_ll.resize(static_cast<size_t>(T));
                    ll_buf = heap_ll.data();
                }
                for (int64_t a = a0; a < a1; ++a) {
                    const bool* vp = val_p + a * T;
                    int64_t v_tcnt = 0;
                    for (int64_t t = 0; t < T; ++t) v_tcnt += vp[t] ? 1 : 0;
                    if (v_tcnt == 0) { out_p[a] = qnan; continue; }
                    std::memset(counts, 0, static_cast<size_t>(num_bins) * sizeof(int64_t));
                    const TSim* sp = sim_p + a * T;
                    int64_t valid_cnt = 0;
                    for (int64_t t = 0; t < T; ++t) {
                        const double sv = static_cast<double>(sp[t]);
                        if (std::isnan(sv)) continue;
                        counts[find_bin(sv)]++;
                        ++valid_cnt;
                    }
                    const double denom = static_cast<double>(valid_cnt * R_effective) + smooth_total;
                    for (int64_t b = 0; b < num_bins; ++b) {
                        logp[b] = std::log((static_cast<double>(counts[b] * R_effective) + additive_smoothing) / denom);
                    }
                    const TLog* lp = log_p + a * T;
                    for (int64_t t = 0; t < T; ++t) {
                        if (!vp[t]) { ll_buf[t] = 0.0; continue; }
                        const double lv = static_cast<double>(lp[t]);
                        const int64_t lb = std::isnan(lv) ? last_bin : find_bin(lv);
                        ll_buf[t] = logp[lb];
                    }
                    out_p[a] = bbx_pairwise_sum_f64(ll_buf, T) / static_cast<double>(v_tcnt);
                }
            });
        } else {
            const double denom_valid = static_cast<double>(R_effective) + smooth_total;
            const double log_p_match = std::log((static_cast<double>(R_effective) + additive_smoothing) / denom_valid);
            const double log_p_miss = std::log(additive_smoothing / denom_valid);
            const double log_p_nan = std::log(additive_smoothing / smooth_total);
            bbx_parallel_for_chunks(A, num_workers, 64, [&](int64_t a0, int64_t a1, int64_t) {
                double stack_ll[128];
                std::vector<double> heap_ll;
                double* ll_buf = stack_ll;
                if (T > 128) { heap_ll.resize(static_cast<size_t>(T)); ll_buf = heap_ll.data(); }
                for (int64_t a = a0; a < a1; ++a) {
                    const bool* vp = val_p + a * T;
                    const TSim* sp = sim_p + a * T;
                    const TLog* lp = log_p + a * T;
                    int64_t v_tcnt = 0;
                    for (int64_t t = 0; t < T; ++t) {
                        if (!vp[t]) { ll_buf[t] = 0.0; continue; }
                        ++v_tcnt;
                        const double sv = static_cast<double>(sp[t]);
                        if (std::isnan(sv)) {
                            ll_buf[t] = log_p_nan;
                        } else {
                            const double lv = static_cast<double>(lp[t]);
                            const int64_t lb = std::isnan(lv) ? last_bin : find_bin(lv);
                            const int64_t sb = find_bin(sv);
                            ll_buf[t] = (lb == sb) ? log_p_match : log_p_miss;
                        }
                    }
                    out_p[a] = (v_tcnt == 0) ? qnan : (bbx_pairwise_sum_f64(ll_buf, T) / static_cast<double>(v_tcnt));
                }
            });
        }
        return;
    }

    if (treat_timesteps_independently) {
        bbx_parallel_for_chunks(A, num_workers, 32, [&](int64_t a0, int64_t a1, int64_t) {
            int64_t stack_counts[64];
            double stack_logp[64];
            double stack_ll[128];
            std::vector<int64_t> heap_counts;
            std::vector<double> heap_logp, heap_ll;
            int64_t* counts = stack_counts;
            double* logp = stack_logp;
            double* ll_buf = stack_ll;
            if (num_bins > 64) {
                heap_counts.resize(static_cast<size_t>(num_bins));
                heap_logp.resize(static_cast<size_t>(num_bins));
                counts = heap_counts.data();
                logp = heap_logp.data();
            }
            if (T > 128) { heap_ll.resize(static_cast<size_t>(T)); ll_buf = heap_ll.data(); }
            for (int64_t a = a0; a < a1; ++a) {
                const bool* vp = val_p + a * T;
                int64_t v_tcnt = 0;
                for (int64_t t = 0; t < T; ++t) v_tcnt += vp[t] ? 1 : 0;
                if (v_tcnt == 0) { out_p[a] = qnan; continue; }
                std::memset(counts, 0, static_cast<size_t>(num_bins) * sizeof(int64_t));
                const TSim* sp = sim_p + a * RT;
                int64_t valid_cnt = 0;
                for (int64_t idx = 0; idx < RT; ++idx) {
                    const double sv = static_cast<double>(sp[idx]);
                    if (std::isnan(sv)) continue;
                    counts[find_bin(sv)]++;
                    ++valid_cnt;
                }
                const double denom = static_cast<double>(valid_cnt) + smooth_total;
                for (int64_t b = 0; b < num_bins; ++b) {
                    logp[b] = std::log((static_cast<double>(counts[b]) + additive_smoothing) / denom);
                }
                const TLog* lp = log_p + a * T;
                for (int64_t t = 0; t < T; ++t) {
                    if (!vp[t]) { ll_buf[t] = 0.0; continue; }
                    const double lv = static_cast<double>(lp[t]);
                    const int64_t lb = std::isnan(lv) ? last_bin : find_bin(lv);
                    ll_buf[t] = logp[lb];
                }
                out_p[a] = bbx_pairwise_sum_f64(ll_buf, T) / static_cast<double>(v_tcnt);
            }
        });
    } else {
        bbx_parallel_for_chunks(A, num_workers, 32, [&](int64_t a0, int64_t a1, int64_t) {
            double stack_ll[128];
            std::vector<double> heap_ll;
            double* ll_buf = stack_ll;
            if (T > 128) { heap_ll.resize(static_cast<size_t>(T)); ll_buf = heap_ll.data(); }
            for (int64_t a = a0; a < a1; ++a) {
                const bool* vp = val_p + a * T;
                const TSim* sp = sim_p + a * RT;
                const TLog* lp = log_p + a * T;
                int64_t v_tcnt = 0;
                for (int64_t t = 0; t < T; ++t) {
                    if (!vp[t]) { ll_buf[t] = 0.0; continue; }
                    ++v_tcnt;
                    const double lv = static_cast<double>(lp[t]);
                    const int64_t lb = std::isnan(lv) ? last_bin : find_bin(lv);
                    int64_t match_cnt = 0;
                    int64_t valid_cnt = 0;
                    if (!valid_range) {
                        for (int64_t r = 0; r < R_stored; ++r) {
                            const double sv = static_cast<double>(sp[r * T + t]);
                            if (!std::isnan(sv)) { ++valid_cnt; ++match_cnt; }
                        }
                    } else if (lb == 0) {
                        const double hi = ep[1];
                        for (int64_t r = 0; r < R_stored; ++r) {
                            const double sv = static_cast<double>(sp[r * T + t]);
                            if (std::isnan(sv)) continue;
                            ++valid_cnt;
                            if (sv < hi) ++match_cnt;
                        }
                    } else if (lb == last_bin) {
                        const double lo = ep[last_bin];
                        for (int64_t r = 0; r < R_stored; ++r) {
                            const double sv = static_cast<double>(sp[r * T + t]);
                            if (std::isnan(sv)) continue;
                            ++valid_cnt;
                            if (sv >= lo) ++match_cnt;
                        }
                    } else {
                        const double lo = ep[lb];
                        const double hi = ep[lb + 1];
                        for (int64_t r = 0; r < R_stored; ++r) {
                            const double sv = static_cast<double>(sp[r * T + t]);
                            if (std::isnan(sv)) continue;
                            ++valid_cnt;
                            if (sv >= lo && sv < hi) ++match_cnt;
                        }
                    }
                    const double denom = static_cast<double>(valid_cnt) + smooth_total;
                    ll_buf[t] = std::log((static_cast<double>(match_cnt) + additive_smoothing) / denom);
                }
                out_p[a] = (v_tcnt == 0) ? qnan : (bbx_pairwise_sum_f64(ll_buf, T) / static_cast<double>(v_tcnt));
            }
        });
    }
}

torch::Tensor wosac_histogram_ll_reduce_mt_cpu(
        torch::Tensor log_values,
        torch::Tensor sim_values,
        torch::Tensor valid_mask,
        int64_t R_effective,
        double min_val,
        double max_val,
        int64_t num_bins,
        double additive_smoothing,
        bool treat_timesteps_independently,
        int64_t num_workers) {
    TORCH_CHECK(log_values.device().is_cpu() && sim_values.device().is_cpu() && valid_mask.device().is_cpu(),
                "wosac_histogram_ll_reduce_mt_cpu expects CPU tensors");
    TORCH_CHECK(log_values.dim() == 3 && sim_values.dim() == 3 && log_values.size(1) == 1,
                "log_values (A,1,T) and sim_values (A,R,T) must be 3D tensors");
    const int64_t A = sim_values.size(0);
    const int64_t R_stored = sim_values.size(1);
    const int64_t T = sim_values.size(2);
    TORCH_CHECK(log_values.size(0) == A && log_values.size(2) == T, "shape mismatch");
    const bool vm_ok = (valid_mask.dim() == 2 && valid_mask.size(0) == A && valid_mask.size(1) == T) ||
                       (valid_mask.dim() == 3 && valid_mask.size(0) == A && valid_mask.size(1) == 1 && valid_mask.size(2) == T);
    TORCH_CHECK(vm_ok, "valid_mask must have shape (A, T) or (A, 1, T)");
    TORCH_CHECK(num_bins >= 1, "num_bins must be >= 1");
    TORCH_CHECK(R_effective == R_stored || (R_stored == 1 && R_effective >= 1), "invalid R_effective");

    auto lc = log_values.contiguous();
    auto sc = sim_values.contiguous();
    auto vc = valid_mask.to(torch::kBool).contiguous();
    auto out = torch::empty({A}, torch::TensorOptions().dtype(torch::kFloat64));
    if (A == 0) return out;
    if (T == 0) {
        out.fill_(std::numeric_limits<double>::quiet_NaN());
        return out;
    }

    const auto lt = lc.scalar_type();
    const auto st = sc.scalar_type();
    TORCH_CHECK((lt == torch::kFloat32 || lt == torch::kFloat64) &&
                (st == torch::kFloat32 || st == torch::kFloat64),
                "wosac_histogram_ll_reduce_mt_cpu expects float32 or float64 tensors");

    double* out_p = out.data_ptr<double>();
    const bool* vp = vc.data_ptr<bool>();
    if (lt == torch::kFloat32 && st == torch::kFloat32) {
        wosac_histogram_ll_reduce_mt_impl(
            lc.data_ptr<float>(), sc.data_ptr<float>(), vp, out_p,
            A, R_stored, R_effective, T, min_val, max_val, num_bins,
            additive_smoothing, treat_timesteps_independently, num_workers);
    } else if (lt == torch::kFloat64 && st == torch::kFloat64) {
        wosac_histogram_ll_reduce_mt_impl(
            lc.data_ptr<double>(), sc.data_ptr<double>(), vp, out_p,
            A, R_stored, R_effective, T, min_val, max_val, num_bins,
            additive_smoothing, treat_timesteps_independently, num_workers);
    } else if (lt == torch::kFloat32 && st == torch::kFloat64) {
        wosac_histogram_ll_reduce_mt_impl(
            lc.data_ptr<float>(), sc.data_ptr<double>(), vp, out_p,
            A, R_stored, R_effective, T, min_val, max_val, num_bins,
            additive_smoothing, treat_timesteps_independently, num_workers);
    } else {
        wosac_histogram_ll_reduce_mt_impl(
            lc.data_ptr<double>(), sc.data_ptr<float>(), vp, out_p,
            A, R_stored, R_effective, T, min_val, max_val, num_bins,
            additive_smoothing, treat_timesteps_independently, num_workers);
    }
    return out;
}
// - fourier_embed_eval_cpu: AVX-512/AVX2 fused sincos + L2-tiled SGEMM + SIMD LN+ReLU
// - radius_2d_cpu: O(N) 2D spatial hash grid matching torch.addcmul FMA cutoff
// - smart_edge_attn_cpu: sorted-dst L2-tiled fused LN(r)+KR/VR + AVX2 8-head softmax
// ============================================================================
#if BBX_HAVE_X86_SIMD
static inline int bbx_cpu_fma_level() {
    static const int lvl = []() -> int {
        if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma")) return 2;
        if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return 1;
        return 0;
    }();
    return lvl;
}
#endif

static void bbx_layernorm_scalar(
        const float* src,
        float* dst,
        int64_t rows,
        int64_t H,
        const float* __restrict__ bias,
        const float* __restrict__ ln_w,
        const float* __restrict__ ln_b,
        float eps,
        bool relu) {
    const float inv_H = 1.0f / static_cast<float>(H);
    for (int64_t r = 0; r < rows; ++r) {
        const float* srow = src + r * H;
        float* drow = dst + r * H;
        double sum = 0.0;
        if (bias != nullptr) {
            for (int64_t j = 0; j < H; ++j) {
                const float v = srow[j] + bias[j];
                drow[j] = v;
                sum += static_cast<double>(v);
            }
        } else {
            for (int64_t j = 0; j < H; ++j) {
                sum += static_cast<double>(srow[j]);
            }
        }
        const float mean = static_cast<float>(sum * static_cast<double>(inv_H));
        double var_sum = 0.0;
        const float* xrow = (bias != nullptr) ? drow : srow;
        for (int64_t j = 0; j < H; ++j) {
            const double diff = static_cast<double>(xrow[j] - mean);
            var_sum += diff * diff;
        }
        const float inv_std = 1.0f / std::sqrt(static_cast<float>(var_sum * static_cast<double>(inv_H)) + eps);
        if (relu) {
            for (int64_t j = 0; j < H; ++j) {
                const float v = (xrow[j] - mean) * inv_std * ln_w[j] + ln_b[j];
                drow[j] = !(v <= 0.0f) ? v : 0.0f;
            }
        } else {
            for (int64_t j = 0; j < H; ++j) {
                drow[j] = (xrow[j] - mean) * inv_std * ln_w[j] + ln_b[j];
            }
        }
    }
}

#if BBX_HAVE_X86_SIMD
BBX_TARGET_AVX512_FMA static void bbx_layernorm_avx512(
        const float* src,
        float* dst,
        int64_t rows,
        int64_t H,
        const float* __restrict__ bias,
        const float* __restrict__ ln_w,
        const float* __restrict__ ln_b,
        float eps,
        bool relu) {
    const float inv_H = 1.0f / static_cast<float>(H);
    const __m512 vzero = _mm512_setzero_ps();
    for (int64_t r = 0; r < rows; ++r) {
        const float* srow = src + r * H;
        float* drow = dst + r * H;
        __m512 vsum = _mm512_setzero_ps();
        if (bias != nullptr) {
            for (int64_t j = 0; j < H; j += 16) {
                const __m512 v = _mm512_add_ps(_mm512_loadu_ps(srow + j), _mm512_loadu_ps(bias + j));
                _mm512_storeu_ps(drow + j, v);
                vsum = _mm512_add_ps(vsum, v);
            }
        } else {
            for (int64_t j = 0; j < H; j += 16) {
                vsum = _mm512_add_ps(vsum, _mm512_loadu_ps(srow + j));
            }
        }
        const float mean = _mm512_reduce_add_ps(vsum) * inv_H;
        const __m512 vmean = _mm512_set1_ps(mean);
        const float* xrow = (bias != nullptr) ? drow : srow;
        __m512 vvar = _mm512_setzero_ps();
        for (int64_t j = 0; j < H; j += 16) {
            const __m512 diff = _mm512_sub_ps(_mm512_loadu_ps(xrow + j), vmean);
            vvar = _mm512_fmadd_ps(diff, diff, vvar);
        }
        const float inv_std = 1.0f / std::sqrt(_mm512_reduce_add_ps(vvar) * inv_H + eps);
        const __m512 vinv = _mm512_set1_ps(inv_std);
        if (relu) {
            for (int64_t j = 0; j < H; j += 16) {
                const __m512 diff = _mm512_sub_ps(_mm512_loadu_ps(xrow + j), vmean);
                const __m512 norm = _mm512_mul_ps(diff, vinv);
                const __m512 y = _mm512_fmadd_ps(norm, _mm512_loadu_ps(ln_w + j), _mm512_loadu_ps(ln_b + j));
                const __mmask16 keep = _mm512_cmp_ps_mask(y, vzero, _CMP_NLE_UQ);
                _mm512_storeu_ps(drow + j, _mm512_mask_mov_ps(vzero, keep, y));
            }
        } else {
            for (int64_t j = 0; j < H; j += 16) {
                const __m512 diff = _mm512_sub_ps(_mm512_loadu_ps(xrow + j), vmean);
                const __m512 norm = _mm512_mul_ps(diff, vinv);
                const __m512 y = _mm512_fmadd_ps(norm, _mm512_loadu_ps(ln_w + j), _mm512_loadu_ps(ln_b + j));
                _mm512_storeu_ps(drow + j, y);
            }
        }
    }
}

BBX_TARGET_AVX2_FMA static inline float bbx_hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, s);
    s = _mm_add_ss(s, shuf);
    return _mm_cvtss_f32(s);
}

BBX_TARGET_AVX2_FMA static void bbx_layernorm_avx2(
        const float* src,
        float* dst,
        int64_t rows,
        int64_t H,
        const float* __restrict__ bias,
        const float* __restrict__ ln_w,
        const float* __restrict__ ln_b,
        float eps,
        bool relu) {
    const float inv_H = 1.0f / static_cast<float>(H);
    const __m256 vzero = _mm256_setzero_ps();
    for (int64_t r = 0; r < rows; ++r) {
        const float* srow = src + r * H;
        float* drow = dst + r * H;
        __m256 vsum = _mm256_setzero_ps();
        if (bias != nullptr) {
            for (int64_t j = 0; j < H; j += 8) {
                const __m256 v = _mm256_add_ps(_mm256_loadu_ps(srow + j), _mm256_loadu_ps(bias + j));
                _mm256_storeu_ps(drow + j, v);
                vsum = _mm256_add_ps(vsum, v);
            }
        } else {
            for (int64_t j = 0; j < H; j += 8) {
                vsum = _mm256_add_ps(vsum, _mm256_loadu_ps(srow + j));
            }
        }
        const float mean = bbx_hsum256_ps(vsum) * inv_H;
        const __m256 vmean = _mm256_set1_ps(mean);
        const float* xrow = (bias != nullptr) ? drow : srow;
        __m256 vvar = _mm256_setzero_ps();
        for (int64_t j = 0; j < H; j += 8) {
            const __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(xrow + j), vmean);
            vvar = _mm256_fmadd_ps(diff, diff, vvar);
        }
        const float inv_std = 1.0f / std::sqrt(bbx_hsum256_ps(vvar) * inv_H + eps);
        const __m256 vinv = _mm256_set1_ps(inv_std);
        if (relu) {
            for (int64_t j = 0; j < H; j += 8) {
                const __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(xrow + j), vmean);
                const __m256 norm = _mm256_mul_ps(diff, vinv);
                const __m256 y = _mm256_fmadd_ps(norm, _mm256_loadu_ps(ln_w + j), _mm256_loadu_ps(ln_b + j));
                const __m256 keep = _mm256_cmp_ps(y, vzero, _CMP_NLE_UQ);
                _mm256_storeu_ps(drow + j, _mm256_blendv_ps(vzero, y, keep));
            }
        } else {
            for (int64_t j = 0; j < H; j += 8) {
                const __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(xrow + j), vmean);
                const __m256 norm = _mm256_mul_ps(diff, vinv);
                const __m256 y = _mm256_fmadd_ps(norm, _mm256_loadu_ps(ln_w + j), _mm256_loadu_ps(ln_b + j));
                _mm256_storeu_ps(drow + j, y);
            }
        }
    }
}

// Cephes/SLEEF 3-part Cody-Waite fused sincos_ps (< 1.5e-7 abs err on |x| <= 8192, scalar fallback outside)
BBX_TARGET_AVX512_FMA static inline void bbx_sincos16_avx512(__m512 x, float* dst_cos, float* dst_sin) {
    const __m512 ax = _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(x), _mm512_set1_epi32(0x7fffffff)));
    const __mmask16 bad = _mm512_cmp_ps_mask(ax, _mm512_set1_ps(8192.0f), _CMP_NLE_UQ);

    const __m512 jf = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(0.636619772367581343f)),
                                           _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512i q = _mm512_cvtps_epi32(jf);
    __m512 r = _mm512_fnmadd_ps(jf, _mm512_set1_ps(1.5703125f), x);
    r = _mm512_fnmadd_ps(jf, _mm512_set1_ps(4.837512969970703125e-4f), r);
    r = _mm512_fnmadd_ps(jf, _mm512_set1_ps(7.549789948768648e-8f), r);
    const __m512 r2 = _mm512_mul_ps(r, r);

    __m512 sp = _mm512_fmadd_ps(r2, _mm512_set1_ps(2.7557314297e-6f), _mm512_set1_ps(-1.9841270114e-4f));
    sp = _mm512_fmadd_ps(r2, sp, _mm512_set1_ps(8.3333337680e-3f));
    sp = _mm512_fmadd_ps(r2, sp, _mm512_set1_ps(-1.6666667163e-1f));
    const __m512 s = _mm512_fmadd_ps(_mm512_mul_ps(r, r2), sp, r);

    __m512 cp = _mm512_fmadd_ps(r2, _mm512_set1_ps(2.4801587642e-5f), _mm512_set1_ps(-1.3888889225e-3f));
    cp = _mm512_fmadd_ps(r2, cp, _mm512_set1_ps(4.1666667908e-2f));
    cp = _mm512_fmadd_ps(r2, cp, _mm512_set1_ps(-0.5f));
    const __m512 c = _mm512_fmadd_ps(r2, cp, _mm512_set1_ps(1.0f));

    const __m512i v1 = _mm512_set1_epi32(1);
    const __m512i v2 = _mm512_set1_epi32(2);
    const __m512i vsign = _mm512_set1_epi32(static_cast<int>(0x80000000u));
    const __mmask16 swap_m = _mm512_test_epi32_mask(q, v1);
    const __m512 sin_abs = _mm512_mask_mov_ps(s, swap_m, c);
    const __m512 cos_abs = _mm512_mask_mov_ps(c, swap_m, s);
    const __mmask16 neg_s = _mm512_test_epi32_mask(q, v2);
    const __mmask16 neg_c = _mm512_test_epi32_mask(_mm512_add_epi32(q, v1), v2);
    const __m512 sin_v = _mm512_castsi512_ps(_mm512_mask_xor_epi32(
        _mm512_castps_si512(sin_abs), neg_s, _mm512_castps_si512(sin_abs), vsign));
    const __m512 cos_v = _mm512_castsi512_ps(_mm512_mask_xor_epi32(
        _mm512_castps_si512(cos_abs), neg_c, _mm512_castps_si512(cos_abs), vsign));

    _mm512_storeu_ps(dst_cos, cos_v);
    _mm512_storeu_ps(dst_sin, sin_v);
    if (__builtin_expect(bad != 0, 0)) {
        alignas(64) float xv[16];
        _mm512_store_ps(xv, x);
        __mmask16 bm = bad;
        while (bm != 0) {
            const int j = __builtin_ctz(static_cast<unsigned int>(bm));
            bm = static_cast<__mmask16>(bm & (bm - 1));
            dst_cos[j] = std::cos(xv[j]);
            dst_sin[j] = std::sin(xv[j]);
        }
    }
}

BBX_TARGET_AVX512_FMA static void bbx_fill_fourier_feat_avx512(
        const float* __restrict__ c_p,
        int64_t n0, int64_t m, int64_t D, int64_t d,
        const float* __restrict__ fd, int64_t F,
        float* __restrict__ feat_base) {
    const int64_t feat_dim = 2 * F + 1;
    if (F == 64) {
        const __m512 f0 = _mm512_loadu_ps(fd + 0);
        const __m512 f1 = _mm512_loadu_ps(fd + 16);
        const __m512 f2 = _mm512_loadu_ps(fd + 32);
        const __m512 f3 = _mm512_loadu_ps(fd + 48);
        for (int64_t r = 0; r < m; ++r) {
            const float cv = c_p[(n0 + r) * D + d];
            const __m512 vcv = _mm512_set1_ps(cv);
            float* dst = feat_base + r * feat_dim;
            bbx_sincos16_avx512(_mm512_mul_ps(vcv, f0), dst + 0, dst + 64);
            bbx_sincos16_avx512(_mm512_mul_ps(vcv, f1), dst + 16, dst + 80);
            bbx_sincos16_avx512(_mm512_mul_ps(vcv, f2), dst + 32, dst + 96);
            bbx_sincos16_avx512(_mm512_mul_ps(vcv, f3), dst + 48, dst + 112);
            dst[128] = cv;
        }
        return;
    }
    for (int64_t r = 0; r < m; ++r) {
        const float cv = c_p[(n0 + r) * D + d];
        const __m512 vcv = _mm512_set1_ps(cv);
        float* dst = feat_base + r * feat_dim;
        int64_t k = 0;
        for (; k + 16 <= F; k += 16) {
            bbx_sincos16_avx512(_mm512_mul_ps(vcv, _mm512_loadu_ps(fd + k)), dst + k, dst + F + k);
        }
        for (; k < F; ++k) {
            const float ang = cv * fd[k];
            dst[k] = std::cos(ang);
            dst[F + k] = std::sin(ang);
        }
        dst[2 * F] = cv;
    }
}

BBX_TARGET_AVX2_FMA static inline void bbx_sincos8_avx2(__m256 x, float* dst_cos, float* dst_sin) {
    const __m256 ax = _mm256_and_ps(x, _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff)));
    const int bad = _mm256_movemask_ps(_mm256_cmp_ps(ax, _mm256_set1_ps(8192.0f), _CMP_NLE_UQ));

    const __m256 jf = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(0.636619772367581343f)),
                                      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256i q = _mm256_cvtps_epi32(jf);
    __m256 r = _mm256_fnmadd_ps(jf, _mm256_set1_ps(1.5703125f), x);
    r = _mm256_fnmadd_ps(jf, _mm256_set1_ps(4.837512969970703125e-4f), r);
    r = _mm256_fnmadd_ps(jf, _mm256_set1_ps(7.549789948768648e-8f), r);
    const __m256 r2 = _mm256_mul_ps(r, r);

    __m256 sp = _mm256_fmadd_ps(r2, _mm256_set1_ps(2.7557314297e-6f), _mm256_set1_ps(-1.9841270114e-4f));
    sp = _mm256_fmadd_ps(r2, sp, _mm256_set1_ps(8.3333337680e-3f));
    sp = _mm256_fmadd_ps(r2, sp, _mm256_set1_ps(-1.6666667163e-1f));
    const __m256 s = _mm256_fmadd_ps(_mm256_mul_ps(r, r2), sp, r);

    __m256 cp = _mm256_fmadd_ps(r2, _mm256_set1_ps(2.4801587642e-5f), _mm256_set1_ps(-1.3888889225e-3f));
    cp = _mm256_fmadd_ps(r2, cp, _mm256_set1_ps(4.1666667908e-2f));
    cp = _mm256_fmadd_ps(r2, cp, _mm256_set1_ps(-0.5f));
    const __m256 c = _mm256_fmadd_ps(r2, cp, _mm256_set1_ps(1.0f));

    const __m256i v1 = _mm256_set1_epi32(1);
    const __m256i swap_m = _mm256_cmpeq_epi32(_mm256_and_si256(q, v1), v1);
    const __m256 swap_f = _mm256_castsi256_ps(swap_m);
    const __m256 sin_abs = _mm256_blendv_ps(s, c, swap_f);
    const __m256 cos_abs = _mm256_blendv_ps(c, s, swap_f);
    const __m256 sign_s = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(q, _mm256_set1_epi32(2)), 30));
    const __m256 sign_c = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_and_si256(_mm256_add_epi32(q, v1), _mm256_set1_epi32(2)), 30));
    _mm256_storeu_ps(dst_cos, _mm256_xor_ps(cos_abs, sign_c));
    _mm256_storeu_ps(dst_sin, _mm256_xor_ps(sin_abs, sign_s));
    if (__builtin_expect(bad != 0, 0)) {
        alignas(32) float xv[8];
        _mm256_store_ps(xv, x);
        int bm = bad;
        while (bm != 0) {
            const int j = __builtin_ctz(static_cast<unsigned int>(bm));
            bm &= bm - 1;
            dst_cos[j] = std::cos(xv[j]);
            dst_sin[j] = std::sin(xv[j]);
        }
    }
}

BBX_TARGET_AVX2_FMA static void bbx_fill_fourier_feat_avx2(
        const float* __restrict__ c_p,
        int64_t n0, int64_t m, int64_t D, int64_t d,
        const float* __restrict__ fd, int64_t F,
        float* __restrict__ feat_base) {
    const int64_t feat_dim = 2 * F + 1;
    for (int64_t r = 0; r < m; ++r) {
        const float cv = c_p[(n0 + r) * D + d];
        const __m256 vcv = _mm256_set1_ps(cv);
        float* dst = feat_base + r * feat_dim;
        int64_t k = 0;
        for (; k + 8 <= F; k += 8) {
            bbx_sincos8_avx2(_mm256_mul_ps(vcv, _mm256_loadu_ps(fd + k)), dst + k, dst + F + k);
        }
        for (; k < F; ++k) {
            const float ang = cv * fd[k];
            dst[k] = std::cos(ang);
            dst[F + k] = std::sin(ang);
        }
        dst[2 * F] = cv;
    }
}

BBX_TARGET_AVX2_FMA static inline __m256 bbx_exp8_neg_avx2(__m256 x) {
    // Accurate degree-6 exp(x) for x <= 0 (~1e-7 max abs err; exact 0 for x < -87.3)
    const __m256 xc = _mm256_max_ps(x, _mm256_set1_ps(-88.3762626647949f));
    const __m256 kf = _mm256_round_ps(_mm256_mul_ps(xc, _mm256_set1_ps(1.4426950408889634f)),
                                      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256i k = _mm256_cvtps_epi32(kf);
    __m256 z = _mm256_fnmadd_ps(kf, _mm256_set1_ps(0.693359375f), xc);
    z = _mm256_fnmadd_ps(kf, _mm256_set1_ps(-2.12194440e-4f), z);

    __m256 p = _mm256_fmadd_ps(z, _mm256_set1_ps(1.3888889e-3f), _mm256_set1_ps(8.33333377e-3f));
    p = _mm256_fmadd_ps(z, p, _mm256_set1_ps(4.16666679e-2f));
    p = _mm256_fmadd_ps(z, p, _mm256_set1_ps(1.66666672e-1f));
    p = _mm256_fmadd_ps(z, p, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(z, p, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(z, p, _mm256_set1_ps(1.0f));

    const __m256i k_safe = _mm256_max_epi32(k, _mm256_set1_epi32(-126));
    const __m256 pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(k_safe, _mm256_set1_epi32(127)), 23));
    const __m256 res = _mm256_mul_ps(p, pow2);
    const __m256 ok = _mm256_cmp_ps(x, _mm256_set1_ps(-87.3f), _CMP_GE_OQ);
    const __m256 is_nan = _mm256_cmp_ps(x, x, _CMP_UNORD_Q);
    return _mm256_blendv_ps(_mm256_and_ps(res, ok), x, is_nan);
}
#endif

static inline void bbx_layernorm_dispatch(
        const float* src,
        float* dst,
        int64_t rows,
        int64_t H,
        const float* __restrict__ bias,
        const float* __restrict__ ln_w,
        const float* __restrict__ ln_b,
        float eps,
        bool relu) {
#if BBX_HAVE_X86_SIMD
    const int lvl = bbx_cpu_fma_level();
    if (lvl == 2 && (H & 15) == 0) {
        bbx_layernorm_avx512(src, dst, rows, H, bias, ln_w, ln_b, eps, relu);
        return;
    }
    if (lvl >= 1 && (H & 7) == 0) {
        bbx_layernorm_avx2(src, dst, rows, H, bias, ln_w, ln_b, eps, relu);
        return;
    }
#endif
    bbx_layernorm_scalar(src, dst, rows, H, bias, ln_w, ln_b, eps, relu);
}

static inline void bbx_fill_fourier_feat(
        const float* __restrict__ c_p,
        int64_t n0, int64_t m, int64_t D, int64_t d,
        const float* __restrict__ fd, int64_t F,
        float* __restrict__ feat_base) {
#if BBX_HAVE_X86_SIMD
    const int lvl = bbx_cpu_fma_level();
    if (lvl == 2 && F >= 16) {
        bbx_fill_fourier_feat_avx512(c_p, n0, m, D, d, fd, F, feat_base);
        return;
    }
    if (lvl >= 1 && F >= 8) {
        bbx_fill_fourier_feat_avx2(c_p, n0, m, D, d, fd, F, feat_base);
        return;
    }
#endif
    const int64_t feat_dim = 2 * F + 1;
    for (int64_t r = 0; r < m; ++r) {
        const float cv = c_p[(n0 + r) * D + d];
        float* dst = feat_base + r * feat_dim;
        for (int64_t k = 0; k < F; ++k) {
            const float ang = cv * fd[k];
            dst[k] = std::cos(ang);
            dst[F + k] = std::sin(ang);
        }
        dst[2 * F] = cv;
    }
}

torch::Tensor fourier_embed_eval_cpu(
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
        torch::Tensor out_b) {
    TORCH_CHECK(c_in.device().is_cpu() && freq_2pi.device().is_cpu() &&
                w0.device().is_cpu() && b0.device().is_cpu() &&
                ln_w.device().is_cpu() && ln_b.device().is_cpu() &&
                w1.device().is_cpu() && b1_sum.device().is_cpu() &&
                out_ln_w.device().is_cpu() && out_ln_b.device().is_cpu() &&
                out_w.device().is_cpu() && out_b.device().is_cpu(),
                "fourier_embed_eval_cpu expects CPU tensors");
    TORCH_CHECK(c_in.scalar_type() == torch::kFloat32 && freq_2pi.scalar_type() == torch::kFloat32 &&
                w0.scalar_type() == torch::kFloat32 && b0.scalar_type() == torch::kFloat32 &&
                ln_w.scalar_type() == torch::kFloat32 && ln_b.scalar_type() == torch::kFloat32 &&
                w1.scalar_type() == torch::kFloat32 && b1_sum.scalar_type() == torch::kFloat32 &&
                out_ln_w.scalar_type() == torch::kFloat32 && out_ln_b.scalar_type() == torch::kFloat32 &&
                out_w.scalar_type() == torch::kFloat32 && out_b.scalar_type() == torch::kFloat32,
                "fourier_embed_eval_cpu expects float32 tensors");
    TORCH_CHECK(c_in.dim() == 2 && freq_2pi.dim() == 2 && w0.dim() == 3 && b0.dim() == 2 &&
                ln_w.dim() == 2 && ln_b.dim() == 2 && w1.dim() == 3 && b1_sum.dim() == 1 &&
                out_ln_w.dim() == 1 && out_ln_b.dim() == 1 && out_w.dim() == 2 && out_b.dim() == 1,
                "fourier_embed_eval_cpu tensor rank mismatch");
    auto c_c = c_in.contiguous();
    auto f_c = freq_2pi.contiguous();
    auto w0_c = w0.contiguous();
    auto b0_c = b0.contiguous();
    auto lnw_c = ln_w.contiguous();
    auto lnb_c = ln_b.contiguous();
    auto w1_c = w1.contiguous();
    auto b1s_c = b1_sum.contiguous();
    auto olnw_c = out_ln_w.contiguous();
    auto olnb_c = out_ln_b.contiguous();
    auto outw_t = out_w.transpose(0, 1).contiguous();
    auto outb_c = out_b.contiguous();

    const int64_t N = c_c.size(0);
    const int64_t D = c_c.size(1);
    const int64_t F = f_c.size(1);
    const int64_t feat_dim = 2 * F + 1;
    const int64_t H = w0_c.size(2);
    TORCH_CHECK(f_c.size(0) == D && w0_c.size(0) == D && w0_c.size(1) == feat_dim &&
                b0_c.size(0) == D && b0_c.size(1) == H &&
                lnw_c.size(0) == D && lnw_c.size(1) == H &&
                lnb_c.size(0) == D && lnb_c.size(1) == H &&
                w1_c.size(0) == D && w1_c.size(1) == H && w1_c.size(2) == H &&
                b1s_c.size(0) == H && olnw_c.size(0) == H && olnb_c.size(0) == H &&
                out_w.size(0) == H && out_w.size(1) == H && outb_c.size(0) == H,
                "fourier_embed_eval_cpu shape mismatch");

    auto out = torch::empty({N, H}, c_c.options());
    if (N == 0) return out;

    std::vector<torch::Tensor> w0_slices(static_cast<size_t>(D));
    std::vector<torch::Tensor> w1_slices(static_cast<size_t>(D));
    for (int64_t d = 0; d < D; ++d) {
        w0_slices[d] = w0_c[d];
        w1_slices[d] = w1_c[d];
    }

    const float* c_p = c_c.data_ptr<float>();
    const float* f_p = f_c.data_ptr<float>();
    const float* b0_p = b0_c.data_ptr<float>();
    const float* lnw_p = lnw_c.data_ptr<float>();
    const float* lnb_p = lnb_c.data_ptr<float>();
    const float* b1s_p = b1s_c.data_ptr<float>();
    const float* olnw_p = olnw_c.data_ptr<float>();
    const float* olnb_p = olnb_c.data_ptr<float>();
    const float ln_eps_f = static_cast<float>(ln_eps);
    const float out_ln_eps_f = static_cast<float>(out_ln_eps);

    constexpr int64_t kTile = 1024;
    const int64_t num_tiles = (N + kTile - 1) / kTile;

    const auto scratch_opts = torch::TensorOptions().dtype(c_c.scalar_type()).device(c_c.device());
    at::parallel_for(0, num_tiles, 1, [&](int64_t t0, int64_t t1) {
        torch::NoGradGuard no_grad;
        const int64_t tile_rows = std::min(kTile, N);
        auto feat_buf = torch::empty({tile_rows, feat_dim}, scratch_opts);
        auto h_buf = torch::empty({tile_rows, H}, scratch_opts);
        auto acc_buf = torch::empty({tile_rows, H}, scratch_opts);
        float* feat_base = feat_buf.data_ptr<float>();
        float* h_base = h_buf.data_ptr<float>();
        float* acc_base = acc_buf.data_ptr<float>();

        for (int64_t ti = t0; ti < t1; ++ti) {
            const int64_t n0 = ti * kTile;
            const int64_t m = std::min(kTile, N - n0);
            auto feat_view = (m == tile_rows) ? feat_buf : feat_buf.narrow(0, 0, m);
            auto h_view = (m == tile_rows) ? h_buf : h_buf.narrow(0, 0, m);
            auto acc_view = (m == tile_rows) ? acc_buf : acc_buf.narrow(0, 0, m);
            auto out_view = out.narrow(0, n0, m);

            for (int64_t r = 0; r < m; ++r) {
                std::memcpy(acc_base + r * H, b1s_p, static_cast<size_t>(H) * sizeof(float));
            }

            for (int64_t d = 0; d < D; ++d) {
                bbx_fill_fourier_feat(c_p, n0, m, D, d, f_p + d * F, F, feat_base);
                at::mm_out(h_view, feat_view, w0_slices[d]);
                bbx_layernorm_dispatch(
                    h_base, h_base, m, H, b0_p + d * H, lnw_p + d * H, lnb_p + d * H, ln_eps_f, true);
                at::addmm_out(acc_view, acc_view, h_view, w1_slices[d]);
            }

            bbx_layernorm_dispatch(acc_base, acc_base, m, H, nullptr, olnw_p, olnb_p, out_ln_eps_f, true);
            at::addmm_out(out_view, outb_c, acc_view, outw_t);
        }
    });
    return out;
}

torch::Tensor radius_2d_cpu(
        torch::Tensor x,
        torch::Tensor y,
        torch::Tensor ptr_x,
        torch::Tensor ptr_y,
        double r,
        int64_t max_num_neighbors,
        bool exclude_self,
        bool swap_out) {
    TORCH_CHECK(x.device().is_cpu() && y.device().is_cpu() &&
                ptr_x.device().is_cpu() && ptr_y.device().is_cpu(),
                "radius_2d_cpu expects CPU tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 && y.scalar_type() == torch::kFloat32,
                "radius_2d_cpu expects float32 x and y");
    TORCH_CHECK(x.dim() == 2 && x.size(1) == 2 && y.dim() == 2 && y.size(1) == 2,
                "radius_2d_cpu expects (N, 2) x and y");
    TORCH_CHECK(ptr_x.dim() == 1 && ptr_y.dim() == 1 &&
                ptr_x.size(0) >= 1 && ptr_x.size(0) == ptr_y.size(0),
                "radius_2d_cpu expects matching 1D ptr_x and ptr_y with len >= 1");

    auto xc = x.contiguous();
    auto yc = y.contiguous();
    auto px_c = ptr_x.to(torch::kInt64).contiguous();
    auto py_c = ptr_y.to(torch::kInt64).contiguous();
    const int64_t G = px_c.size(0) - 1;
    const int64_t nx_tot = xc.size(0);
    const int64_t ny_tot = yc.size(0);
    const int64_t* pxp = px_c.data_ptr<int64_t>();
    const int64_t* pyp = py_c.data_ptr<int64_t>();
    for (int64_t g = 0; g < G; ++g) {
        TORCH_CHECK(pxp[g] >= 0 && pxp[g] <= pxp[g + 1] && pxp[g + 1] <= nx_tot,
                    "radius_2d_cpu ptr_x out of bounds");
        TORCH_CHECK(pyp[g] >= 0 && pyp[g] <= pyp[g + 1] && pyp[g + 1] <= ny_tot,
                    "radius_2d_cpu ptr_y out of bounds");
    }
    if (G <= 0 || nx_tot == 0 || ny_tot == 0 || !(r > 0.0)) {
        return torch::empty({2, 0}, torch::TensorOptions().dtype(torch::kInt64));
    }

    // Convention shared with CUDA & PyTorch backends: max_num_neighbors <= 0 means unlimited.
    const int64_t eff_max = (max_num_neighbors > 0)
        ? max_num_neighbors : std::numeric_limits<int64_t>::max();

    const float* xp = xc.data_ptr<float>();
    const float* yp = yc.data_ptr<float>();
    const float r_sq = static_cast<float>(r * r);
    // Inflate grid cell size slightly above max(r, sqrt(r_sq)) so IEEE-754 float32 distance
    // rounding + double reciprocal rounding can NEVER split a valid neighbor pair across >= 2 cells.
    const bool r_sq_finite = std::isfinite(r_sq) && (r_sq > 0.0f);
    const double r_eff = r_sq_finite ? std::max(r, std::sqrt(static_cast<double>(r_sq))) : r;
    const double r_cell = r_eff * (1.0 + 1e-5);
    const double r_inv = 1.0 / r_cell;

    std::vector<int64_t> out_rows;
    std::vector<int64_t> out_cols;
    const int64_t res_cap = std::min<int64_t>(eff_max, 32);
    out_rows.reserve(static_cast<size_t>(ny_tot) * static_cast<size_t>(res_cap));
    out_cols.reserve(out_rows.capacity());

    std::vector<int64_t> matched;
    matched.reserve(static_cast<size_t>(std::min<int64_t>(eff_max, 1024)) + 32);

    auto cell_hash = [](int64_t cx, int64_t cy, uint64_t mask) -> uint32_t {
        uint64_t h = static_cast<uint64_t>(cx) * 73856093ULL ^ static_cast<uint64_t>(cy) * 19349663ULL;
        return static_cast<uint32_t>(h & mask);
    };

    for (int64_t g = 0; g < G; ++g) {
        const int64_t xs = pxp[g], xe = pxp[g + 1];
        const int64_t ys = pyp[g], ye = pyp[g + 1];
        const int64_t nx = xe - xs;
        const int64_t ny = ye - ys;
        if (nx <= 0 || ny <= 0) continue;

        bool use_grid = (nx > 32 && r_sq_finite && std::isfinite(r_cell) && std::isfinite(r_inv) &&
                         nx < (1LL << 26));
        const double lim = 1e9 * r_cell;
        if (use_grid) {
            if (!std::isfinite(lim)) {
                use_grid = false;
            } else {
                for (int64_t i = xs; i < xe; ++i) {
                    const float vx = xp[i * 2], vy = xp[i * 2 + 1];
                    if (!std::isfinite(vx) || !std::isfinite(vy) ||
                        std::fabs(static_cast<double>(vx)) > lim ||
                        std::fabs(static_cast<double>(vy)) > lim) {
                        use_grid = false;
                        break;
                    }
                }
            }
        }

        if (!use_grid) {
            for (int64_t yi = ys; yi < ye; ++yi) {
                const float qx = yp[yi * 2], qy = yp[yi * 2 + 1];
                int64_t cnt = 0;
                for (int64_t xi = xs; xi < xe; ++xi) {
                    if (exclude_self && xi == yi) continue;
                    const float dx = qx - xp[xi * 2];
                    const float dy = qy - xp[xi * 2 + 1];
                    if (std::fmaf(dy, dy, dx * dx) < r_sq) {
                        out_rows.push_back(yi);
                        out_cols.push_back(xi);
                        if (++cnt >= eff_max) break;
                    }
                }
            }
            continue;
        }

        uint64_t B = 64ULL;
        const uint64_t target_B = static_cast<uint64_t>(nx) * 2ULL;
        while (B < target_B) B <<= 1;
        const uint64_t bmask = B - 1ULL;

        std::vector<int32_t> counts(static_cast<size_t>(B), 0);
        std::vector<uint32_t> key_b(static_cast<size_t>(nx));
        for (int64_t i = 0; i < nx; ++i) {
            const int64_t xi = xs + i;
            const int64_t cx = static_cast<int64_t>(std::floor(static_cast<double>(xp[xi * 2]) * r_inv));
            const int64_t cy = static_cast<int64_t>(std::floor(static_cast<double>(xp[xi * 2 + 1]) * r_inv));
            const uint32_t b = cell_hash(cx, cy, bmask);
            key_b[i] = b;
            counts[b]++;
        }

        std::vector<int32_t> head(static_cast<size_t>(B) + 1, 0);
        for (uint64_t b = 0; b < B; ++b) head[b + 1] = head[b] + counts[b];
        std::vector<int32_t> cur(head.begin(), head.begin() + static_cast<ptrdiff_t>(B));
        std::vector<int64_t> ids(static_cast<size_t>(nx));
        for (int64_t i = 0; i < nx; ++i) {
            ids[cur[key_b[i]]++] = xs + i;
        }

        for (int64_t yi = ys; yi < ye; ++yi) {
            const float qx = yp[yi * 2], qy = yp[yi * 2 + 1];
            if (!std::isfinite(qx) || !std::isfinite(qy)) continue;
            if (std::fabs(static_cast<double>(qx)) > lim || std::fabs(static_cast<double>(qy)) > lim) {
                int64_t cnt = 0;
                for (int64_t xi = xs; xi < xe; ++xi) {
                    if (exclude_self && xi == yi) continue;
                    const float dx = qx - xp[xi * 2];
                    const float dy = qy - xp[xi * 2 + 1];
                    if (std::fmaf(dy, dy, dx * dx) < r_sq) {
                        out_rows.push_back(yi);
                        out_cols.push_back(xi);
                        if (++cnt >= eff_max) break;
                    }
                }
                continue;
            }
            const int64_t qcx = static_cast<int64_t>(std::floor(static_cast<double>(qx) * r_inv));
            const int64_t qcy = static_cast<int64_t>(std::floor(static_cast<double>(qy) * r_inv));

            uint32_t uniq_b[9];
            int nb = 0;
            for (int dcx = -1; dcx <= 1; ++dcx) {
                for (int dcy = -1; dcy <= 1; ++dcy) {
                    const uint32_t b = cell_hash(qcx + dcx, qcy + dcy, bmask);
                    if (head[b] == head[b + 1]) continue;
                    bool dup = false;
                    for (int u = 0; u < nb; ++u) {
                        if (uniq_b[u] == b) { dup = true; break; }
                    }
                    if (!dup) uniq_b[nb++] = b;
                }
            }
            matched.clear();
            for (int u = 0; u < nb; ++u) {
                const uint32_t b = uniq_b[u];
                const int32_t s = head[b], e = head[b + 1];
                for (int32_t p = s; p < e; ++p) {
                    const int64_t xi = ids[p];
                    if (exclude_self && xi == yi) continue;
                    const float dx = qx - xp[xi * 2];
                    const float dy = qy - xp[xi * 2 + 1];
                    if (std::fmaf(dy, dy, dx * dx) < r_sq) {
                        matched.push_back(xi);
                    }
                }
            }
            if (matched.empty()) continue;
            if (matched.size() > 1) {
                std::sort(matched.begin(), matched.end());
            }
            const int64_t keep = std::min<int64_t>(static_cast<int64_t>(matched.size()), eff_max);
            for (int64_t m = 0; m < keep; ++m) {
                out_rows.push_back(yi);
                out_cols.push_back(matched[m]);
            }
        }
    }

    const int64_t E = static_cast<int64_t>(out_rows.size());
    auto out = torch::empty({2, E}, torch::TensorOptions().dtype(torch::kInt64));
    if (E > 0) {
        int64_t* r0 = out.data_ptr<int64_t>();
        int64_t* r1 = r0 + E;
        if (swap_out) {
            std::memcpy(r0, out_cols.data(), static_cast<size_t>(E) * sizeof(int64_t));
            std::memcpy(r1, out_rows.data(), static_cast<size_t>(E) * sizeof(int64_t));
        } else {
            std::memcpy(r0, out_rows.data(), static_cast<size_t>(E) * sizeof(int64_t));
            std::memcpy(r1, out_cols.data(), static_cast<size_t>(E) * sizeof(int64_t));
        }
    }
    return out;
}

#if BBX_HAVE_X86_SIMD
// Specialized AVX2+FMA 8-head x 8-dim (HD=64) node attention: single pass over edges per stage
BBX_TARGET_AVX2_FMA static void bbx_attn_node_h8d8_avx2(
        const float* __restrict__ qi,
        const float* __restrict__ k_p,
        const float* __restrict__ v_p,
        const float* __restrict__ kvr_base,  // nullptr if !has_r; row stride 128 ([kr:64, vr:64])
        const int64_t* __restrict__ src_p,
        const int32_t* __restrict__ edge_ids, // nullptr when dst_sorted (edge id = p0 + u)
        int32_t p0, int32_t deg, int32_t kvr_e0,
        float scale_f,
        float* __restrict__ scores, // [deg * 8]
        float* __restrict__ out_i) {
    const __m256 vq0 = _mm256_loadu_ps(qi + 0);
    const __m256 vq1 = _mm256_loadu_ps(qi + 8);
    const __m256 vq2 = _mm256_loadu_ps(qi + 16);
    const __m256 vq3 = _mm256_loadu_ps(qi + 24);
    const __m256 vq4 = _mm256_loadu_ps(qi + 32);
    const __m256 vq5 = _mm256_loadu_ps(qi + 40);
    const __m256 vq6 = _mm256_loadu_ps(qi + 48);
    const __m256 vq7 = _mm256_loadu_ps(qi + 56);
    __m256 vmax = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
    __m256 vnan = _mm256_setzero_ps();
    const __m256 vscale = _mm256_set1_ps(scale_f);

    if (kvr_base != nullptr) {
        for (int32_t u = 0; u < deg; ++u) {
            const int32_t e = edge_ids ? edge_ids[p0 + u] : (p0 + u);
            const float* ks = k_p + src_p[e] * 64;
            const float* kr = kvr_base + static_cast<int64_t>(e - kvr_e0) * 128;
            alignas(32) float sc[8];
            sc[0] = bbx_hsum256_ps(_mm256_mul_ps(vq0, _mm256_add_ps(_mm256_loadu_ps(ks + 0), _mm256_loadu_ps(kr + 0))));
            sc[1] = bbx_hsum256_ps(_mm256_mul_ps(vq1, _mm256_add_ps(_mm256_loadu_ps(ks + 8), _mm256_loadu_ps(kr + 8))));
            sc[2] = bbx_hsum256_ps(_mm256_mul_ps(vq2, _mm256_add_ps(_mm256_loadu_ps(ks + 16), _mm256_loadu_ps(kr + 16))));
            sc[3] = bbx_hsum256_ps(_mm256_mul_ps(vq3, _mm256_add_ps(_mm256_loadu_ps(ks + 24), _mm256_loadu_ps(kr + 24))));
            sc[4] = bbx_hsum256_ps(_mm256_mul_ps(vq4, _mm256_add_ps(_mm256_loadu_ps(ks + 32), _mm256_loadu_ps(kr + 32))));
            sc[5] = bbx_hsum256_ps(_mm256_mul_ps(vq5, _mm256_add_ps(_mm256_loadu_ps(ks + 40), _mm256_loadu_ps(kr + 40))));
            sc[6] = bbx_hsum256_ps(_mm256_mul_ps(vq6, _mm256_add_ps(_mm256_loadu_ps(ks + 48), _mm256_loadu_ps(kr + 48))));
            sc[7] = bbx_hsum256_ps(_mm256_mul_ps(vq7, _mm256_add_ps(_mm256_loadu_ps(ks + 56), _mm256_loadu_ps(kr + 56))));
            const __m256 vs = _mm256_mul_ps(_mm256_load_ps(sc), vscale);
            _mm256_storeu_ps(scores + u * 8, vs);
            vmax = _mm256_max_ps(vmax, vs);
            vnan = _mm256_or_ps(vnan, _mm256_cmp_ps(vs, vs, _CMP_UNORD_Q));
        }
    } else {
        for (int32_t u = 0; u < deg; ++u) {
            const int32_t e = edge_ids ? edge_ids[p0 + u] : (p0 + u);
            const float* ks = k_p + src_p[e] * 64;
            alignas(32) float sc[8];
            sc[0] = bbx_hsum256_ps(_mm256_mul_ps(vq0, _mm256_loadu_ps(ks + 0)));
            sc[1] = bbx_hsum256_ps(_mm256_mul_ps(vq1, _mm256_loadu_ps(ks + 8)));
            sc[2] = bbx_hsum256_ps(_mm256_mul_ps(vq2, _mm256_loadu_ps(ks + 16)));
            sc[3] = bbx_hsum256_ps(_mm256_mul_ps(vq3, _mm256_loadu_ps(ks + 24)));
            sc[4] = bbx_hsum256_ps(_mm256_mul_ps(vq4, _mm256_loadu_ps(ks + 32)));
            sc[5] = bbx_hsum256_ps(_mm256_mul_ps(vq5, _mm256_loadu_ps(ks + 40)));
            sc[6] = bbx_hsum256_ps(_mm256_mul_ps(vq6, _mm256_loadu_ps(ks + 48)));
            sc[7] = bbx_hsum256_ps(_mm256_mul_ps(vq7, _mm256_loadu_ps(ks + 56)));
            const __m256 vs = _mm256_mul_ps(_mm256_load_ps(sc), vscale);
            _mm256_storeu_ps(scores + u * 8, vs);
            vmax = _mm256_max_ps(vmax, vs);
            vnan = _mm256_or_ps(vnan, _mm256_cmp_ps(vs, vs, _CMP_UNORD_Q));
        }
    }
    // Any NaN score in a head sets vmax to qNaN for that head, matching PyTorch/generic softmax.
    vmax = _mm256_or_ps(vmax, vnan);

    __m256 va0 = _mm256_setzero_ps(), va1 = _mm256_setzero_ps();
    __m256 va2 = _mm256_setzero_ps(), va3 = _mm256_setzero_ps();
    __m256 va4 = _mm256_setzero_ps(), va5 = _mm256_setzero_ps();
    __m256 va6 = _mm256_setzero_ps(), va7 = _mm256_setzero_ps();
    __m256 vden = _mm256_setzero_ps();

    if (kvr_base != nullptr) {
        for (int32_t u = 0; u < deg; ++u) {
            const __m256 vw = bbx_exp8_neg_avx2(_mm256_sub_ps(_mm256_loadu_ps(scores + u * 8), vmax));
            vden = _mm256_add_ps(vden, vw);
            alignas(32) float w[8];
            _mm256_store_ps(w, vw);
            const int32_t e = edge_ids ? edge_ids[p0 + u] : (p0 + u);
            const float* vs = v_p + src_p[e] * 64;
            const float* vr = kvr_base + static_cast<int64_t>(e - kvr_e0) * 128 + 64;
            va0 = _mm256_fmadd_ps(_mm256_set1_ps(w[0]), _mm256_add_ps(_mm256_loadu_ps(vs + 0), _mm256_loadu_ps(vr + 0)), va0);
            va1 = _mm256_fmadd_ps(_mm256_set1_ps(w[1]), _mm256_add_ps(_mm256_loadu_ps(vs + 8), _mm256_loadu_ps(vr + 8)), va1);
            va2 = _mm256_fmadd_ps(_mm256_set1_ps(w[2]), _mm256_add_ps(_mm256_loadu_ps(vs + 16), _mm256_loadu_ps(vr + 16)), va2);
            va3 = _mm256_fmadd_ps(_mm256_set1_ps(w[3]), _mm256_add_ps(_mm256_loadu_ps(vs + 24), _mm256_loadu_ps(vr + 24)), va3);
            va4 = _mm256_fmadd_ps(_mm256_set1_ps(w[4]), _mm256_add_ps(_mm256_loadu_ps(vs + 32), _mm256_loadu_ps(vr + 32)), va4);
            va5 = _mm256_fmadd_ps(_mm256_set1_ps(w[5]), _mm256_add_ps(_mm256_loadu_ps(vs + 40), _mm256_loadu_ps(vr + 40)), va5);
            va6 = _mm256_fmadd_ps(_mm256_set1_ps(w[6]), _mm256_add_ps(_mm256_loadu_ps(vs + 48), _mm256_loadu_ps(vr + 48)), va6);
            va7 = _mm256_fmadd_ps(_mm256_set1_ps(w[7]), _mm256_add_ps(_mm256_loadu_ps(vs + 56), _mm256_loadu_ps(vr + 56)), va7);
        }
    } else {
        for (int32_t u = 0; u < deg; ++u) {
            const __m256 vw = bbx_exp8_neg_avx2(_mm256_sub_ps(_mm256_loadu_ps(scores + u * 8), vmax));
            vden = _mm256_add_ps(vden, vw);
            alignas(32) float w[8];
            _mm256_store_ps(w, vw);
            const int32_t e = edge_ids ? edge_ids[p0 + u] : (p0 + u);
            const float* vs = v_p + src_p[e] * 64;
            va0 = _mm256_fmadd_ps(_mm256_set1_ps(w[0]), _mm256_loadu_ps(vs + 0), va0);
            va1 = _mm256_fmadd_ps(_mm256_set1_ps(w[1]), _mm256_loadu_ps(vs + 8), va1);
            va2 = _mm256_fmadd_ps(_mm256_set1_ps(w[2]), _mm256_loadu_ps(vs + 16), va2);
            va3 = _mm256_fmadd_ps(_mm256_set1_ps(w[3]), _mm256_loadu_ps(vs + 24), va3);
            va4 = _mm256_fmadd_ps(_mm256_set1_ps(w[4]), _mm256_loadu_ps(vs + 32), va4);
            va5 = _mm256_fmadd_ps(_mm256_set1_ps(w[5]), _mm256_loadu_ps(vs + 40), va5);
            va6 = _mm256_fmadd_ps(_mm256_set1_ps(w[6]), _mm256_loadu_ps(vs + 48), va6);
            va7 = _mm256_fmadd_ps(_mm256_set1_ps(w[7]), _mm256_loadu_ps(vs + 56), va7);
        }
    }

    alignas(32) float inv_den[8];
    const __m256 vinv = _mm256_div_ps(_mm256_set1_ps(1.0f), _mm256_add_ps(vden, _mm256_set1_ps(1e-16f)));
    _mm256_store_ps(inv_den, vinv);
    _mm256_storeu_ps(out_i + 0, _mm256_mul_ps(va0, _mm256_set1_ps(inv_den[0])));
    _mm256_storeu_ps(out_i + 8, _mm256_mul_ps(va1, _mm256_set1_ps(inv_den[1])));
    _mm256_storeu_ps(out_i + 16, _mm256_mul_ps(va2, _mm256_set1_ps(inv_den[2])));
    _mm256_storeu_ps(out_i + 24, _mm256_mul_ps(va3, _mm256_set1_ps(inv_den[3])));
    _mm256_storeu_ps(out_i + 32, _mm256_mul_ps(va4, _mm256_set1_ps(inv_den[4])));
    _mm256_storeu_ps(out_i + 40, _mm256_mul_ps(va5, _mm256_set1_ps(inv_den[5])));
    _mm256_storeu_ps(out_i + 48, _mm256_mul_ps(va6, _mm256_set1_ps(inv_den[6])));
    _mm256_storeu_ps(out_i + 56, _mm256_mul_ps(va7, _mm256_set1_ps(inv_den[7])));
}
#endif

static void bbx_attn_node_generic(
        const float* __restrict__ qi_all,
        const float* __restrict__ k_p,
        const float* __restrict__ v_p,
        const float* __restrict__ kvr_base,
        const int64_t* __restrict__ src_p,
        const int32_t* __restrict__ edge_ids,
        int32_t p0, int32_t deg, int32_t kvr_e0,
        int64_t num_heads, int64_t head_dim, float scale_f,
        std::vector<float>& scores,
        std::vector<float>& acc,
        float* __restrict__ out_all) {
    const int64_t HD = num_heads * head_dim;
    const int64_t HD2 = HD * 2;
    if (static_cast<int32_t>(scores.size()) < deg) scores.resize(static_cast<size_t>(deg));
    if (static_cast<int64_t>(acc.size()) < head_dim) acc.resize(static_cast<size_t>(head_dim));

    for (int64_t h = 0; h < num_heads; ++h) {
        const int64_t h_off = h * head_dim;
        const float* qi = qi_all + h_off;
        float max_s = -std::numeric_limits<float>::infinity();
        if (kvr_base != nullptr) {
            for (int32_t u = 0; u < deg; ++u) {
                const int32_t e = edge_ids ? edge_ids[p0 + u] : (p0 + u);
                const float* ks = k_p + src_p[e] * HD + h_off;
                const float* kre = kvr_base + static_cast<int64_t>(e - kvr_e0) * HD2 + h_off;
                float dot = 0.0f;
                for (int64_t d = 0; d < head_dim; ++d) dot += qi[d] * (ks[d] + kre[d]);
                const float sc = dot * scale_f;
                scores[u] = sc;
                if (sc > max_s) max_s = sc;
            }
        } else {
            for (int32_t u = 0; u < deg; ++u) {
                const int32_t e = edge_ids ? edge_ids[p0 + u] : (p0 + u);
                const float* ks = k_p + src_p[e] * HD + h_off;
                float dot = 0.0f;
                for (int64_t d = 0; d < head_dim; ++d) dot += qi[d] * ks[d];
                const float sc = dot * scale_f;
                scores[u] = sc;
                if (sc > max_s) max_s = sc;
            }
        }
        std::fill(acc.begin(), acc.begin() + head_dim, 0.0f);
        float den = 0.0f;
        if (kvr_base != nullptr) {
            for (int32_t u = 0; u < deg; ++u) {
                const float w = std::exp(scores[u] - max_s);
                den += w;
                const int32_t e = edge_ids ? edge_ids[p0 + u] : (p0 + u);
                const float* vs = v_p + src_p[e] * HD + h_off;
                const float* vre = kvr_base + static_cast<int64_t>(e - kvr_e0) * HD2 + HD + h_off;
                for (int64_t d = 0; d < head_dim; ++d) acc[d] += w * (vs[d] + vre[d]);
            }
        } else {
            for (int32_t u = 0; u < deg; ++u) {
                const float w = std::exp(scores[u] - max_s);
                den += w;
                const int32_t e = edge_ids ? edge_ids[p0 + u] : (p0 + u);
                const float* vs = v_p + src_p[e] * HD + h_off;
                for (int64_t d = 0; d < head_dim; ++d) acc[d] += w * vs[d];
            }
        }
        const float inv_den = 1.0f / (den + 1e-16f);
        float* out_h = out_all + h_off;
        for (int64_t d = 0; d < head_dim; ++d) out_h[d] = acc[d] * inv_den;
    }
}

torch::Tensor smart_edge_attn_cpu(
        torch::Tensor q,
        torch::Tensor k,
        torch::Tensor v,
        c10::optional<torch::Tensor> r_opt,
        c10::optional<torch::Tensor> pr_w_opt,
        c10::optional<torch::Tensor> pr_b_opt,
        double pr_eps,
        c10::optional<torch::Tensor> w_krvr_t_opt,
        c10::optional<torch::Tensor> b_krvr_opt,
        torch::Tensor edge_index,
        int64_t num_heads,
        int64_t head_dim,
        double scale) {
    TORCH_CHECK(q.device().is_cpu() && k.device().is_cpu() && v.device().is_cpu() &&
                edge_index.device().is_cpu(),
                "smart_edge_attn_cpu expects CPU tensors");
    TORCH_CHECK(q.scalar_type() == torch::kFloat32 && k.scalar_type() == torch::kFloat32 &&
                v.scalar_type() == torch::kFloat32,
                "smart_edge_attn_cpu expects float32 q, k, v");
    TORCH_CHECK(num_heads > 0 && head_dim > 0, "num_heads and head_dim must be > 0");
    auto check_qkv_shape = [&](const torch::Tensor& t, const char* name) {
        if (t.dim() == 2) {
            TORCH_CHECK(t.size(1) == num_heads * head_dim,
                        "smart_edge_attn_cpu ", name, " shape mismatch (expected [N, H*D])");
        } else if (t.dim() == 3) {
            TORCH_CHECK(t.size(1) == num_heads && t.size(2) == head_dim,
                        "smart_edge_attn_cpu ", name, " shape mismatch (expected [N, H, D])");
        } else {
            TORCH_CHECK(false, "smart_edge_attn_cpu expects 2D or 3D ", name);
        }
    };
    check_qkv_shape(q, "q");
    check_qkv_shape(k, "k");
    check_qkv_shape(v, "v");
    TORCH_CHECK(edge_index.dim() == 2 && edge_index.size(0) == 2,
                "smart_edge_attn_cpu expects edge_index of shape (2, E)");
    auto qc = q.contiguous();
    auto kc = k.contiguous();
    auto vc = v.contiguous();
    auto ei_c = edge_index.to(torch::kInt64).contiguous();
    const int64_t n_dst = qc.size(0);
    const int64_t n_src = kc.size(0);
    const int64_t HD = num_heads * head_dim;
    const int64_t E = ei_c.size(1);
    TORCH_CHECK(vc.size(0) == n_src, "smart_edge_attn_cpu k/v n_src mismatch");
    TORCH_CHECK(E <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
                "smart_edge_attn_cpu edge count exceeds int32 limit");

    auto agg = torch::zeros({n_dst, HD}, qc.options());
    if (E == 0 || n_dst == 0) return agg;

    const bool has_r = r_opt.has_value() && r_opt->numel() > 0 && w_krvr_t_opt.has_value();
    torch::Tensor rc, prwc, prbc, wkrc, bkrc;
    const float* r_p = nullptr;
    const float* prw_p = nullptr;
    const float* prb_p = nullptr;
    int64_t r_dim = 0;
    if (has_r) {
        TORCH_CHECK(pr_w_opt.has_value() && pr_b_opt.has_value() && b_krvr_opt.has_value(),
                    "smart_edge_attn_cpu requires pr_w, pr_b, b_krvr when r is provided");
        TORCH_CHECK(r_opt->device().is_cpu() && pr_w_opt->device().is_cpu() &&
                    pr_b_opt->device().is_cpu() && w_krvr_t_opt->device().is_cpu() &&
                    b_krvr_opt->device().is_cpu(),
                    "smart_edge_attn_cpu optional edge tensors must be on CPU");
        TORCH_CHECK(r_opt->scalar_type() == torch::kFloat32 && pr_w_opt->scalar_type() == torch::kFloat32 &&
                    pr_b_opt->scalar_type() == torch::kFloat32 && w_krvr_t_opt->scalar_type() == torch::kFloat32 &&
                    b_krvr_opt->scalar_type() == torch::kFloat32,
                    "smart_edge_attn_cpu optional edge tensors must be float32");
        rc = r_opt->contiguous();
        prwc = pr_w_opt->contiguous();
        prbc = pr_b_opt->contiguous();
        wkrc = w_krvr_t_opt->contiguous();
        bkrc = b_krvr_opt->contiguous();
        TORCH_CHECK(rc.dim() == 2 && rc.size(0) == E, "r must have shape (E, r_dim)");
        r_dim = rc.size(1);
        TORCH_CHECK(prwc.dim() == 1 && prwc.size(0) == r_dim &&
                    prbc.dim() == 1 && prbc.size(0) == r_dim &&
                    wkrc.dim() == 2 && wkrc.size(0) == r_dim && wkrc.size(1) == 2 * HD &&
                    bkrc.dim() == 1 && bkrc.size(0) == 2 * HD,
                    "smart_edge_attn_cpu edge projection shape mismatch");
        r_p = rc.data_ptr<float>();
        prw_p = prwc.data_ptr<float>();
        prb_p = prbc.data_ptr<float>();
    }

    const int64_t* src_p = ei_c.data_ptr<int64_t>();
    const int64_t* dst_p = src_p + E;

    // Single pass: validate bounds + check whether dst is already monotonic non-decreasing + count degrees
    std::vector<int32_t> dst_ptr(static_cast<size_t>(n_dst) + 1, 0);
    bool dst_sorted = true;
    int64_t prev_d = -1;
    for (int64_t e = 0; e < E; ++e) {
        const int64_t s = src_p[e];
        const int64_t d = dst_p[e];
        TORCH_CHECK(s >= 0 && s < n_src, "smart_edge_attn_cpu src edge index out of bounds: ", s);
        TORCH_CHECK(d >= 0 && d < n_dst, "smart_edge_attn_cpu dst edge index out of bounds: ", d);
        dst_ptr[d + 1]++;
        if (d < prev_d) dst_sorted = false;
        prev_d = d;
    }
    for (int64_t i = 0; i < n_dst; ++i) {
        dst_ptr[i + 1] += dst_ptr[i];
    }

    const float* q_p = qc.data_ptr<float>();
    const float* k_p = kc.data_ptr<float>();
    const float* v_p = vc.data_ptr<float>();
    float* agg_p = agg.data_ptr<float>();
    const float scale_f = static_cast<float>(scale);
    const float pr_eps_f = static_cast<float>(pr_eps);
#if BBX_HAVE_X86_SIMD
    const bool use_h8d8 = (num_heads == 8 && head_dim == 8 && bbx_cpu_fma_level() >= 1);
#endif

    if (dst_sorted) {
        // Zero-allocation L2-tiled path: edges for each dst node are contiguous in [dst_ptr[i], dst_ptr[i+1])
        constexpr int32_t kEdgeTile = 1024;
        std::vector<std::pair<int64_t, int64_t>> tiles;
        tiles.reserve(static_cast<size_t>(E / kEdgeTile) + 16);
        int64_t ti_s = 0;
        while (ti_s < n_dst) {
            // Skip zero-degree prefix
            while (ti_s < n_dst && dst_ptr[ti_s] == dst_ptr[ti_s + 1]) ++ti_s;
            if (ti_s >= n_dst) break;
            const int32_t e0 = dst_ptr[ti_s];
            int64_t ti_e = ti_s + 1;
            while (ti_e < n_dst && (dst_ptr[ti_e + 1] - e0) <= kEdgeTile) ++ti_e;
            tiles.emplace_back(ti_s, ti_e);
            ti_s = ti_e;
        }

        const int64_t num_tiles = static_cast<int64_t>(tiles.size());
        const auto scratch_opts = torch::TensorOptions().dtype(qc.scalar_type()).device(qc.device());
        at::parallel_for(0, num_tiles, 1, [&](int64_t t0, int64_t t1) {
            torch::NoGradGuard no_grad;
            torch::Tensor rn_buf, kvr_buf;
            int64_t buf_cap = 0;
            std::vector<float> scores;
            std::vector<float> acc;
            for (int64_t t = t0; t < t1; ++t) {
                const int64_t i_s = tiles[t].first;
                const int64_t i_e = tiles[t].second;
                const int32_t e0 = dst_ptr[i_s];
                const int32_t e1 = dst_ptr[i_e];
                const int32_t me = e1 - e0;
                if (me <= 0) continue;

                const float* kvr_p = nullptr;
                if (has_r) {
                    if (me > buf_cap) {
                        buf_cap = std::max<int64_t>(me, kEdgeTile);
                        rn_buf = torch::empty({buf_cap, r_dim}, scratch_opts);
                        kvr_buf = torch::empty({buf_cap, 2 * HD}, scratch_opts);
                    }
                    bbx_layernorm_dispatch(
                        r_p + static_cast<int64_t>(e0) * r_dim, rn_buf.data_ptr<float>(),
                        me, r_dim, nullptr, prw_p, prb_p, pr_eps_f, false);
                    auto rn_view = (me == buf_cap) ? rn_buf : rn_buf.narrow(0, 0, me);
                    auto kvr_view = (me == buf_cap) ? kvr_buf : kvr_buf.narrow(0, 0, me);
                    at::addmm_out(kvr_view, bkrc, rn_view, wkrc);
                    kvr_p = kvr_buf.data_ptr<float>();
                }

                for (int64_t i = i_s; i < i_e; ++i) {
                    const int32_t p0 = dst_ptr[i];
                    const int32_t deg = dst_ptr[i + 1] - p0;
                    if (deg == 0) continue;
#if BBX_HAVE_X86_SIMD
                    if (use_h8d8) {
                        if (static_cast<int32_t>(scores.size()) < deg * 8) scores.resize(static_cast<size_t>(deg) * 8);
                        bbx_attn_node_h8d8_avx2(
                            q_p + i * 64, k_p, v_p, kvr_p, src_p, nullptr,
                            p0, deg, e0, scale_f, scores.data(), agg_p + i * 64);
                        continue;
                    }
#endif
                    bbx_attn_node_generic(
                        q_p + i * HD, k_p, v_p, kvr_p, src_p, nullptr,
                        p0, deg, e0, num_heads, head_dim, scale_f, scores, acc, agg_p + i * HD);
                }
            }
        });
        return agg;
    }

    // General unsorted-dst path: tiled LN(r) -> kvr + CSR multi-head attention
    torch::Tensor kvr_all;
    const float* kvr_all_p = nullptr;
    if (has_r) {
        const auto scratch_opts = torch::TensorOptions().dtype(qc.scalar_type()).device(qc.device());
        kvr_all = torch::empty({E, 2 * HD}, scratch_opts);
        constexpr int64_t kRTile = 1024;
        const int64_t n_rt = (E + kRTile - 1) / kRTile;
        at::parallel_for(0, n_rt, 1, [&](int64_t t0, int64_t t1) {
            torch::NoGradGuard no_grad;
            const int64_t cap = std::min(kRTile, E);
            auto rn_buf = torch::empty({cap, r_dim}, scratch_opts);
            float* rn_p = rn_buf.data_ptr<float>();
            for (int64_t t = t0; t < t1; ++t) {
                const int64_t e0 = t * kRTile;
                const int64_t me = std::min(kRTile, E - e0);
                bbx_layernorm_dispatch(r_p + e0 * r_dim, rn_p, me, r_dim, nullptr, prw_p, prb_p, pr_eps_f, false);
                auto rn_view = (me == cap) ? rn_buf : rn_buf.narrow(0, 0, me);
                auto kvr_view = kvr_all.narrow(0, e0, me);
                at::addmm_out(kvr_view, bkrc, rn_view, wkrc);
            }
        });
        kvr_all_p = kvr_all.data_ptr<float>();
    }

    std::vector<int32_t> cur(dst_ptr.begin(), dst_ptr.begin() + n_dst);
    std::vector<int32_t> edge_ids(static_cast<size_t>(E));
    for (int64_t e = 0; e < E; ++e) {
        edge_ids[cur[dst_p[e]]++] = static_cast<int32_t>(e);
    }

    at::parallel_for(0, n_dst, 16, [&](int64_t i0, int64_t i1) {
        std::vector<float> scores;
        std::vector<float> acc;
        for (int64_t i = i0; i < i1; ++i) {
            const int32_t p0 = dst_ptr[i];
            const int32_t deg = dst_ptr[i + 1] - p0;
            if (deg == 0) continue;
#if BBX_HAVE_X86_SIMD
            if (use_h8d8) {
                if (static_cast<int32_t>(scores.size()) < deg * 8) scores.resize(static_cast<size_t>(deg) * 8);
                bbx_attn_node_h8d8_avx2(
                    q_p + i * 64, k_p, v_p, kvr_all_p, src_p, edge_ids.data(),
                    p0, deg, 0, scale_f, scores.data(), agg_p + i * 64);
                continue;
            }
#endif
            bbx_attn_node_generic(
                q_p + i * HD, k_p, v_p, kvr_all_p, src_p, edge_ids.data(),
                p0, deg, 0, num_heads, head_dim, scale_f, scores, acc, agg_p + i * HD);
        }
    });
    return agg;
}

// ============================================================================
// Multi-threaded SMART Scenario Preparation, Token Matching & 3-Slab Collation
// All CPU kernels use explicit std::thread (bbx_parallel_for_workers/chunks),
// always join before return (100% fork-safe, zero POSIX semaphores), and keep
// exact IEEE-754 bit-for-bit parity (0 token flips) with single-item paths.
// ============================================================================

BBX_NO_FMA torch::Tensor match_map_tokens_local_mt_cpu(
        torch::Tensor chunks_f32,
        torch::Tensor cos_f32,
        torch::Tensor sin_f32,
        torch::Tensor sample_flat_f64,
        torch::Tensor sample_sq_f64,
        int64_t cb_handle,
        int64_t num_workers) {
    if (num_workers <= 1 || chunks_f32.dim() != 3 || chunks_f32.size(0) < 512) {
        return match_map_tokens_local_cpu(
            chunks_f32, cos_f32, sin_f32, sample_flat_f64, sample_sq_f64, cb_handle);
    }
    TORCH_CHECK(chunks_f32.device().is_cpu() && cos_f32.device().is_cpu() && sin_f32.device().is_cpu() &&
                sample_flat_f64.device().is_cpu() && sample_sq_f64.device().is_cpu(),
                "match_map_tokens_local_mt_cpu expects CPU tensors");
    TORCH_CHECK(chunks_f32.scalar_type() == torch::kFloat32 &&
                cos_f32.scalar_type() == torch::kFloat32 &&
                sin_f32.scalar_type() == torch::kFloat32,
                "match_map_tokens_local_mt_cpu expects float32 chunks/cos/sin");
    TORCH_CHECK(sample_flat_f64.scalar_type() == torch::kFloat64 &&
                sample_sq_f64.scalar_type() == torch::kFloat64,
                "match_map_tokens_local_mt_cpu expects float64 sample_flat/sample_sq");
    TORCH_CHECK(chunks_f32.size(1) == 3 && chunks_f32.size(2) >= 2,
                "chunks_f32 must have shape (M, 3, >=2), got ", chunks_f32.sizes());
    const int64_t M = chunks_f32.size(0);
    TORCH_CHECK(cos_f32.dim() == 1 && cos_f32.size(0) == M &&
                sin_f32.dim() == 1 && sin_f32.size(0) == M,
                "cos_f32/sin_f32 shape mismatch");
    TORCH_CHECK(sample_flat_f64.dim() == 2 && sample_flat_f64.size(1) == 6,
                "sample_flat_f64 must have shape (K, 6)");
    const int64_t K = sample_flat_f64.size(0);
    TORCH_CHECK(K > 0, "sample_flat_f64 must be non-empty (K > 0)");
    TORCH_CHECK(sample_sq_f64.dim() == 1 && sample_sq_f64.size(0) == K,
                "sample_sq_f64 shape mismatch");

    auto ch = chunks_f32.contiguous();
    auto cc = cos_f32.contiguous();
    auto sc = sin_f32.contiguous();
    auto sf = sample_flat_f64.contiguous();
    auto ssq = sample_sq_f64.contiguous();
    const int64_t stride_c = ch.size(2);
    auto out = torch::empty({M}, torch::TensorOptions().dtype(torch::kInt64));
    if (M == 0) return out;

    auto tree = get_map_kd_by_handle(cb_handle, K);
    if (!tree) {
        tree = get_or_build_map_kd(sf.data_ptr<double>(), ssq.data_ptr<double>(), K);
    }

    const float* ch_p = ch.data_ptr<float>();
    const float* cos_p = cc.data_ptr<float>();
    const float* sin_p = sc.data_ptr<float>();
    int64_t* out_p = out.data_ptr<int64_t>();
    const bool use_avx512 = tree->zero_pt0 && bbx_cpu_has_avx512f_avx2();
    const bool use_avx2 = tree->zero_pt0 && bbx_cpu_has_avx2();

    bbx_parallel_for_chunks(M, num_workers, 256, [&](int64_t m0, int64_t m1, int64_t) {
        const int64_t cnt = m1 - m0;
#if BBX_HAVE_X86_SIMD
        if (use_avx512) {
            match_map_local_loop_avx512(
                ch_p + m0 * 3 * stride_c, cos_p + m0, sin_p + m0, cnt, stride_c, *tree, out_p + m0);
            return;
        }
        if (use_avx2) {
            match_map_local_loop_avx2(
                ch_p + m0 * 3 * stride_c, cos_p + m0, sin_p + m0, cnt, stride_c, *tree, out_p + m0);
            return;
        }
#else
        (void)use_avx512;
        (void)use_avx2;
#endif
        for (int64_t m = m0; m < m1; ++m) {
            const float* base = ch_p + m * 3 * stride_c;
            const float x0 = base[0], y0 = base[1];
            const float dx1 = base[stride_c + 0] - x0;
            const float dy1 = base[stride_c + 1] - y0;
            const float dx2 = base[2 * stride_c + 0] - x0;
            const float dy2 = base[2 * stride_c + 1] - y0;
            const float c = cos_p[m];
            const float s = sin_p[m];
            const double t2 = static_cast<double>(dx1 * c + dy1 * s);
            const double t3 = static_cast<double>((-dx1) * s + dy1 * c);
            const double t4 = static_cast<double>(dx2 * c + dy2 * s);
            const double t5 = static_cast<double>((-dx2) * s + dy2 * c);
            const double tr[6] = {0.0, 0.0, t2, t3, t4, t5};
            out_p[m] = match_map_query_6d_scalar(tr, *tree);
        }
    });
    return out;
}

BBX_NO_FMA void match_tokens_multi_type_step_update_mt_cpu(
        torch::Tensor cur_x,
        torch::Tensor cur_y,
        torch::Tensor cos_cur,
        torch::Tensor sin_cur,
        torch::Tensor prev_pos,
        torch::Tensor prev_heading,
        torch::Tensor cos_f32,
        torch::Tensor sin_f32,
        torch::Tensor valid_prev,
        torch::Tensor agent_types,
        torch::Tensor agent_center_pos,
        int64_t handle_veh,
        int64_t handle_ped,
        int64_t handle_cyc,
        torch::Tensor token_indices,
        torch::Tensor token_pos,
        torch::Tensor token_heading,
        int64_t step_idx,
        int64_t num_workers) {
    TORCH_CHECK(cur_x.device().is_cpu() && cur_y.device().is_cpu() &&
                cos_cur.device().is_cpu() && sin_cur.device().is_cpu() &&
                prev_pos.device().is_cpu() && prev_heading.device().is_cpu() &&
                cos_f32.device().is_cpu() && sin_f32.device().is_cpu() &&
                valid_prev.device().is_cpu() && agent_types.device().is_cpu() &&
                agent_center_pos.device().is_cpu() &&
                token_indices.device().is_cpu() && token_pos.device().is_cpu() &&
                token_heading.device().is_cpu(),
                "match_tokens_multi_type_step_update_mt_cpu expects CPU tensors");
    TORCH_CHECK(prev_pos.is_contiguous() && prev_heading.is_contiguous() &&
                token_indices.is_contiguous() && token_pos.is_contiguous() &&
                token_heading.is_contiguous(),
                "match_tokens_multi_type_step_update_mt_cpu expects contiguous in-place output tensors");
    TORCH_CHECK(cur_x.scalar_type() == torch::kFloat32 && cur_y.scalar_type() == torch::kFloat32 &&
                cos_cur.scalar_type() == torch::kFloat32 && sin_cur.scalar_type() == torch::kFloat32 &&
                prev_pos.scalar_type() == torch::kFloat32 && prev_heading.scalar_type() == torch::kFloat32 &&
                cos_f32.scalar_type() == torch::kFloat32 && sin_f32.scalar_type() == torch::kFloat32 &&
                agent_center_pos.scalar_type() == torch::kFloat32 &&
                token_pos.scalar_type() == torch::kFloat32 && token_heading.scalar_type() == torch::kFloat32,
                "match_tokens_multi_type_step_update_mt_cpu expects float32 position/trig/output tensors");
    TORCH_CHECK(valid_prev.scalar_type() == torch::kBool, "valid_prev must be bool");
    TORCH_CHECK(agent_types.scalar_type() == torch::kInt64 && token_indices.scalar_type() == torch::kInt64,
                "agent_types and token_indices must be int64");

    TORCH_CHECK(token_indices.dim() == 2 && token_indices.size(1) > 0,
                "token_indices must have shape (N, num_tokens) with num_tokens > 0");
    const int64_t N = token_indices.size(0);
    const int64_t num_tokens = token_indices.size(1);
    TORCH_CHECK(step_idx >= 0 && step_idx < num_tokens, "step_idx out of range");

    const bool is_2d = (cur_x.dim() == 2);
    if (is_2d) {
        TORCH_CHECK(cur_x.size(0) == num_tokens && cur_x.size(1) == N &&
                    cur_y.dim() == 2 && cur_y.size(0) == num_tokens && cur_y.size(1) == N &&
                    cos_cur.dim() == 2 && cos_cur.size(0) == num_tokens && cos_cur.size(1) == N &&
                    sin_cur.dim() == 2 && sin_cur.size(0) == num_tokens && sin_cur.size(1) == N &&
                    valid_prev.dim() == 2 && valid_prev.size(0) == num_tokens && valid_prev.size(1) == N,
                    "2D input shape mismatch in match_tokens_multi_type_step_update_mt_cpu");
    } else {
        TORCH_CHECK(cur_x.dim() == 1 && cur_x.size(0) == N &&
                    cur_y.dim() == 1 && cur_y.size(0) == N &&
                    cos_cur.dim() == 1 && cos_cur.size(0) == N &&
                    sin_cur.dim() == 1 && sin_cur.size(0) == N &&
                    valid_prev.dim() == 1 && valid_prev.size(0) == N,
                    "1D input shape mismatch in match_tokens_multi_type_step_update_mt_cpu");
    }
    TORCH_CHECK(prev_pos.dim() == 2 && prev_pos.size(0) == N && prev_pos.size(1) == 2 &&
                prev_heading.dim() == 1 && prev_heading.size(0) == N &&
                cos_f32.dim() == 1 && cos_f32.size(0) == N &&
                sin_f32.dim() == 1 && sin_f32.size(0) == N &&
                agent_types.dim() == 1 && agent_types.size(0) == N &&
                token_pos.dim() == 3 && token_pos.size(0) == N &&
                token_pos.size(1) == num_tokens && token_pos.size(2) == 2 &&
                token_heading.dim() == 2 && token_heading.size(0) == N &&
                token_heading.size(1) == num_tokens,
                "State/output tensor shape mismatch in match_tokens_multi_type_step_update_mt_cpu");

    const bool has_center = (agent_center_pos.numel() > 0);
    if (has_center) {
        TORCH_CHECK(agent_center_pos.dim() == 2 && agent_center_pos.size(0) == N &&
                    agent_center_pos.size(1) == 2,
                    "agent_center_pos must have shape (N, 2) or be empty");
    }

    std::shared_ptr<const MotionKdTree> trees[3] = {
        get_motion_kd_by_handle(handle_veh, -1),
        get_motion_kd_by_handle(handle_ped, -1),
        get_motion_kd_by_handle(handle_cyc, -1),
    };
    TORCH_CHECK(trees[0] && trees[1] && trees[2] &&
                trees[0]->K > 0 && trees[1]->K > 0 && trees[2]->K > 0,
                "match_tokens_multi_type_step_update_mt_cpu requires prepared handles for veh/ped/cyc");
    if (N == 0) return;

    auto cur_x_c = cur_x.contiguous();
    auto cur_y_c = cur_y.contiguous();
    auto cos_cur_c = cos_cur.contiguous();
    auto sin_cur_c = sin_cur.contiguous();
    auto cos_c = cos_f32.contiguous();
    auto sin_c = sin_f32.contiguous();
    auto vp_c = valid_prev.contiguous();
    auto at_c = agent_types.contiguous();
    auto cp_c = has_center ? agent_center_pos.contiguous() : agent_center_pos;

    const int64_t row_off = is_2d ? (step_idx * N) : 0;
    const float* curx_ptr = cur_x_c.data_ptr<float>() + row_off;
    const float* cury_ptr = cur_y_c.data_ptr<float>() + row_off;
    const float* cosc_ptr = cos_cur_c.data_ptr<float>() + row_off;
    const float* sinc_ptr = sin_cur_c.data_ptr<float>() + row_off;
    const bool* vp_ptr = vp_c.data_ptr<bool>() + row_off;

    const bool can_skip_repeat = (is_2d && step_idx > 0);
    const int64_t prev_off = can_skip_repeat ? ((step_idx - 1) * N) : 0;
    const float* curx_prev = can_skip_repeat ? (cur_x_c.data_ptr<float>() + prev_off) : nullptr;
    const float* cury_prev = can_skip_repeat ? (cur_y_c.data_ptr<float>() + prev_off) : nullptr;
    const float* cosc_prev = can_skip_repeat ? (cos_cur_c.data_ptr<float>() + prev_off) : nullptr;
    const float* sinc_prev = can_skip_repeat ? (sin_cur_c.data_ptr<float>() + prev_off) : nullptr;
    const bool* vp_prev = can_skip_repeat ? (vp_c.data_ptr<bool>() + prev_off) : nullptr;

    float* ppos_ptr = prev_pos.data_ptr<float>();
    float* phead_ptr = prev_heading.data_ptr<float>();
    const float* cos_ptr = cos_c.data_ptr<float>();
    const float* sin_ptr = sin_c.data_ptr<float>();
    const int64_t* at_ptr = at_c.data_ptr<int64_t>();
    const float* cp_ptr = has_center ? cp_c.data_ptr<float>() : nullptr;
    int64_t* tidx_ptr = token_indices.data_ptr<int64_t>();
    float* tpos_ptr = token_pos.data_ptr<float>();
    float* thead_ptr = token_heading.data_ptr<float>();

    constexpr float hl = 2.4f;
    constexpr float hw = 1.0f;

    const int64_t eff_w = std::max<int64_t>(1, std::min<int64_t>(num_workers, 24));
    bbx_parallel_for_chunks(N, eff_w, 256, [&](int64_t n0, int64_t n1, int64_t) {
        for (int64_t n = n0; n < n1; ++n) {
            const int64_t raw_ty = at_ptr[n];
            const int64_t slot = n * num_tokens + step_idx;
            if (raw_ty > 2) {
                tidx_ptr[slot] = 0;
                tpos_ptr[slot * 2 + 0] = has_center ? -cp_ptr[n * 2 + 0] : 0.0f;
                tpos_ptr[slot * 2 + 1] = has_center ? -cp_ptr[n * 2 + 1] : 0.0f;
                thead_ptr[slot] = 0.0f;
                continue;
            }
            const int64_t ty = (raw_ty < 0) ? 0 : raw_ty;
            const MotionKdTree& tree = *trees[ty];

            const float cx = curx_ptr[n];
            const float cy = cury_ptr[n];
            const float cc = cosc_ptr[n];
            const float sc = sinc_ptr[n];

            if (can_skip_repeat && !vp_prev[n] &&
                cx == curx_prev[n] && cy == cury_prev[n] &&
                cc == cosc_prev[n] && sc == sinc_prev[n]) {
                const int64_t prev_slot = slot - 1;
                const int64_t k = tidx_ptr[prev_slot];
                if (k >= 0 && k < tree.K) {
                    tidx_ptr[slot] = k;
                    tpos_ptr[slot * 2 + 0] = tpos_ptr[prev_slot * 2 + 0];
                    tpos_ptr[slot * 2 + 1] = tpos_ptr[prev_slot * 2 + 1];
                    thead_ptr[slot] = thead_ptr[prev_slot];
                    if (vp_ptr[n]) {
                        const double px = static_cast<double>(ppos_ptr[n * 2 + 0]);
                        const double py = static_cast<double>(ppos_ptr[n * 2 + 1]);
                        const double ct = static_cast<double>(cos_ptr[n]);
                        const double st = static_cast<double>(sin_ptr[n]);
                        const double* ck = tree.cb_raw.data() + k * 8;
                        const double mw_x0 = ck[0] * ct - ck[1] * st + px, mw_y0 = ck[0] * st + ck[1] * ct + py;
                        const double mw_x1 = ck[2] * ct - ck[3] * st + px, mw_y1 = ck[2] * st + ck[3] * ct + py;
                        const double mw_x2 = ck[4] * ct - ck[5] * st + px, mw_y2 = ck[4] * st + ck[5] * ct + py;
                        const double mw_x3 = ck[6] * ct - ck[7] * st + px, mw_y3 = ck[6] * st + ck[7] * ct + py;
                        ppos_ptr[n * 2 + 0] = static_cast<float>(((mw_x0 + mw_x1) + (mw_x2 + mw_x3)) / 4.0);
                        ppos_ptr[n * 2 + 1] = static_cast<float>(((mw_y0 + mw_y1) + (mw_y2 + mw_y3)) / 4.0);
                        phead_ptr[n] = static_cast<float>(std::atan2(mw_y0 - mw_y3, mw_x0 - mw_x3));
                    }
                    continue;
                }
            }

            const float hl_c = hl * cc;
            const float hl_s = hl * sc;
            const float hw_s = hw * sc;
            const float hw_c = hw * cc;

            const double px = static_cast<double>(ppos_ptr[n * 2 + 0]);
            const double py = static_cast<double>(ppos_ptr[n * 2 + 1]);
            const double ct = static_cast<double>(cos_ptr[n]);
            const double st = static_cast<double>(sin_ptr[n]);

            const double dx0 = static_cast<double>((cx + hl_c) - hw_s) - px;
            const double dy0 = static_cast<double>((cy + hl_s) + hw_c) - py;
            const double dx1 = static_cast<double>((cx + hl_c) + hw_s) - px;
            const double dy1 = static_cast<double>((cy + hl_s) - hw_c) - py;
            const double dx2 = static_cast<double>((cx - hl_c) + hw_s) - px;
            const double dy2 = static_cast<double>((cy - hl_s) - hw_c) - py;
            const double dx3 = static_cast<double>((cx - hl_c) - hw_s) - px;
            const double dy3 = static_cast<double>((cy - hl_s) + hw_c) - py;

            const double qx0 = dx0 * ct + dy0 * st, qy0 = -dx0 * st + dy0 * ct;
            const double qx1 = dx1 * ct + dy1 * st, qy1 = -dx1 * st + dy1 * ct;
            const double qx2 = dx2 * ct + dy2 * st, qy2 = -dx2 * st + dy2 * ct;
            const double qx3 = dx3 * ct + dy3 * st, qy3 = -dx3 * st + dy3 * ct;

            const int64_t seed_k = (step_idx > 0) ? tidx_ptr[slot - 1] : -1;
            const int64_t k = match_single_motion_query(qx0, qy0, qx1, qy1, qx2, qy2, qx3, qy3, tree, seed_k);
            tidx_ptr[slot] = k;

            const double* ck = tree.cb_raw.data() + k * 8;
            const double mw_x0 = ck[0] * ct - ck[1] * st + px, mw_y0 = ck[0] * st + ck[1] * ct + py;
            const double mw_x1 = ck[2] * ct - ck[3] * st + px, mw_y1 = ck[2] * st + ck[3] * ct + py;
            const double mw_x2 = ck[4] * ct - ck[5] * st + px, mw_y2 = ck[4] * st + ck[5] * ct + py;
            const double mw_x3 = ck[6] * ct - ck[7] * st + px, mw_y3 = ck[6] * st + ck[7] * ct + py;

            const float f0x = static_cast<float>(mw_x0), f0y = static_cast<float>(mw_y0);
            const float f1x = static_cast<float>(mw_x1), f1y = static_cast<float>(mw_y1);
            const float f2x = static_cast<float>(mw_x2), f2y = static_cast<float>(mw_y2);
            const float f3x = static_cast<float>(mw_x3), f3y = static_cast<float>(mw_y3);

            float tpx = (((f0x + f1x) + f2x) + f3x) * 0.25f;
            float tpy = (((f0y + f1y) + f2y) + f3y) * 0.25f;
            if (has_center) {
                tpx -= cp_ptr[n * 2 + 0];
                tpy -= cp_ptr[n * 2 + 1];
            }
            tpos_ptr[slot * 2 + 0] = tpx;
            tpos_ptr[slot * 2 + 1] = tpy;
            thead_ptr[slot] = std::atan2(f0y - f3y, f0x - f3x);

            if (vp_ptr[n]) {
                ppos_ptr[n * 2 + 0] = static_cast<float>(((mw_x0 + mw_x1) + (mw_x2 + mw_x3)) / 4.0);
                ppos_ptr[n * 2 + 1] = static_cast<float>(((mw_y0 + mw_y1) + (mw_y2 + mw_y3)) / 4.0);
                phead_ptr[n] = static_cast<float>(std::atan2(mw_y0 - mw_y3, mw_x0 - mw_x3));
            }
        }
    });
}

// Multi-threaded Stage-1 SMART scenario loader & preprocessor:
// Parallel across B binary files -> binary read, max_agents clip, center_pos,
// trajectory cleaning, motion pre-transpose, agent metadata finalization, and
// direct road polyline interpolation into contiguous batch tensors.
// Any per-file I/O/format error sets ok_mask[b]=false without crashing other files.
BBX_NO_FMA std::vector<torch::Tensor> prepare_scenarios_stage1_cpu(
        const std::vector<std::string>& filepaths,
        int64_t T,
        int64_t num_historical_steps,
        int64_t shift,
        int64_t max_agents,
        int64_t num_workers) {
    TORCH_CHECK(T >= 1 && num_historical_steps >= 1 && num_historical_steps <= T && shift >= 1,
                "Invalid prepare_scenarios_stage1_cpu parameters");
    const int64_t B = static_cast<int64_t>(filepaths.size());
    const int64_t num_tokens = (T > 0) ? ((T - 1) / shift) : 0;
    const int64_t n_threads = std::max<int64_t>(1, std::min<int64_t>(num_workers, std::max<int64_t>(1, B)));

    struct Stage1Scen {
        bool ok = false;
        bool pt_empty = false;
        int64_t N = 0;
        int64_t M = 0;
        int64_t av_index = 0;
        float cpx = 0.0f;
        float cpy = 0.0f;
        // Agent arrays (centered pos; uncentered motion inputs extracted before centering)
        std::vector<float> pos;       // [N * T * 2]
        std::vector<float> head;      // [N * T]
        std::vector<float> vel;       // [N * T * 2]
        std::vector<uint8_t> valid;   // [N * T]
        std::vector<int64_t> atype;   // [N]
        std::vector<float> shape;     // [N * T * 3]
        std::vector<int64_t> cat;     // [N]
        std::vector<uint8_t> tok_val; // [N * num_tokens]
        // Uncentered motion matcher slices
        std::vector<float> cur_x;     // [num_tokens * N]
        std::vector<float> cur_y;     // [num_tokens * N]
        std::vector<float> cur_h;     // [num_tokens * N]
        std::vector<uint8_t> v_prev;  // [num_tokens * N]
        std::vector<float> prev_pos;  // [N * 2]
        std::vector<float> prev_h;    // [N]
        // Road token arrays
        std::vector<float> xy6;       // [M * 6] (uncentered)
        std::vector<float> dx0;       // [M]
        std::vector<float> dy0;       // [M]
        std::vector<int64_t> pt_type; // [M]
        std::vector<int64_t> pt_pl_type; // [M]
        std::vector<int64_t> pt_pl_idx;  // [M]
        std::vector<uint8_t> pt_pred;    // [M]
        std::vector<uint8_t> pt_targ;    // [M]
    };

    struct ObjSpan {
        int32_t type;
        int32_t array_size;
        const uint8_t* floats_ptr;
        const uint8_t* valid_ptr;
        float width, length, height;
    };
    struct ThreadScratch {
        std::vector<uint8_t> buf;
        std::vector<ObjSpan> all_objs;
        std::vector<int32_t> kept_indices;
        std::vector<float> seglen;
        std::vector<int64_t> split_indices;
        std::vector<std::pair<int64_t, int64_t>> seg_ranges;
        std::vector<double> dist_along;
        std::vector<int64_t> road_counts;
        std::vector<int64_t> road_rtypes;
        std::vector<int64_t> road_pltypes;
    };

    std::vector<Stage1Scen> scens(static_cast<size_t>(B));
    std::vector<ThreadScratch> scratches(static_cast<size_t>(n_threads));

    constexpr double kDistance = 0.5;
    constexpr int64_t kPolylineSize = 10;
    constexpr double kTwoPi = 2.0 * 3.14159265358979323846;
    constexpr double kTwoPiM = 2.0 * M_PI;
    constexpr int64_t kMaxPredAgents = 32;

    bbx_parallel_for_workers(B, n_threads, [&](int64_t b, int64_t tid) {
        Stage1Scen& out = scens[static_cast<size_t>(b)];
        ThreadScratch& sc = scratches[static_cast<size_t>(tid)];
        const std::string& filepath = filepaths[static_cast<size_t>(b)];

        FILE* f = std::fopen(filepath.c_str(), "rb");
        if (!f) return;
        if (std::fseek(f, 0, SEEK_END) != 0) { std::fclose(f); return; }
        const long fsize_l = std::ftell(f);
        if (fsize_l <= 0) { std::fclose(f); return; }
        std::rewind(f);
        sc.buf.resize(static_cast<size_t>(fsize_l));
        const size_t nread = std::fread(sc.buf.data(), 1, sc.buf.size(), f);
        std::fclose(f);
        if (nread != sc.buf.size()) return;

        const uint8_t* p = sc.buf.data();
        const uint8_t* end = p + sc.buf.size();
        auto read_ok = [&](void* dst, size_t n) -> bool {
            if (static_cast<size_t>(end - p) < n) return false;
            std::memcpy(dst, p, n);
            p += n;
            return true;
        };
        auto skip_ok = [&](size_t n) -> bool {
            if (static_cast<size_t>(end - p) < n) return false;
            p += n;
            return true;
        };

        int32_t sdc_track_index = 0, num_tracks = 0;
        if (!read_ok(&sdc_track_index, 4) || !read_ok(&num_tracks, 4) || num_tracks < 0) return;
        if (!skip_ok(static_cast<size_t>(num_tracks) * 4)) return;

        int32_t num_objects = 0, num_roads = 0;
        if (!read_ok(&num_objects, 4) || !read_ok(&num_roads, 4) || num_objects < 0 || num_roads < 0) return;

        sc.all_objs.clear();
        sc.all_objs.reserve(static_cast<size_t>(num_objects));
        sc.kept_indices.clear();
        sc.kept_indices.reserve(static_cast<size_t>(num_objects));

        for (int32_t i = 0; i < num_objects; ++i) {
            int32_t hdr[4];
            if (!read_ok(hdr, 16)) return;
            const int32_t obj_type = hdr[1];
            const int32_t array_size = hdr[3];
            if (array_size < 0) return;
            const size_t nbytes = static_cast<size_t>(array_size) * 4;
            const uint8_t* floats_ptr = p;
            if (!skip_ok(7 * nbytes)) return;
            const uint8_t* valid_ptr = p;
            if (!skip_ok(nbytes)) return;
            float dims[6];
            int32_t flags[2];
            if (!read_ok(dims, 24) || !read_ok(flags, 8)) return;
            const int32_t num_exit_lanes = flags[1];
            if (num_exit_lanes < 0 || !skip_ok(static_cast<size_t>(num_exit_lanes) * 4)) return;

            sc.all_objs.push_back({obj_type, array_size, floats_ptr, valid_ptr, dims[0], dims[1], dims[2]});
            if (obj_type == 1 || obj_type == 2 || obj_type == 3) {
                sc.kept_indices.push_back(i);
            }
        }

        int64_t sdc_index = 0;
        if (sc.kept_indices.empty()) {
            if (num_objects > 0) {
                const int32_t fb = (sdc_track_index >= 0 && sdc_track_index < num_objects) ? sdc_track_index : 0;
                sc.kept_indices.push_back(fb);
            }
            sdc_index = 0;
        } else {
            auto it = std::find(sc.kept_indices.begin(), sc.kept_indices.end(), sdc_track_index);
            sdc_index = (it != sc.kept_indices.end()) ? static_cast<int64_t>(it - sc.kept_indices.begin()) : 0;
        }

        int64_t N = static_cast<int64_t>(sc.kept_indices.size());
        if (N <= 0) return;

        // Apply max_agents clipping directly on sc.kept_indices (exact float64 dist + stable sort)
        if (max_agents > 0 && N > max_agents && sdc_index >= 0) {
            const int64_t t_ref = num_historical_steps - 1;
            auto get_xy = [&](int64_t ki, double& ox, double& oy) {
                const ObjSpan& o = sc.all_objs[static_cast<size_t>(sc.kept_indices[static_cast<size_t>(ki)])];
                const int64_t asz = static_cast<int64_t>(o.array_size);
                if (t_ref < asz) {
                    const float* tx = reinterpret_cast<const float*>(o.floats_ptr);
                    ox = static_cast<double>(tx[t_ref]);
                    oy = static_cast<double>(tx[asz + t_ref]);
                } else {
                    ox = 0.0; oy = 0.0;
                }
            };
            double sx = 0.0, sy = 0.0;
            get_xy(sdc_index, sx, sy);
            std::vector<std::pair<double, int64_t>> dists(static_cast<size_t>(N));
            for (int64_t i = 0; i < N; ++i) {
                double ox = 0.0, oy = 0.0;
                get_xy(i, ox, oy);
                const double dx = ox - sx;
                const double dy = oy - sy;
                dists[static_cast<size_t>(i)] = {dx * dx + dy * dy, i};
            }
            std::stable_sort(dists.begin(), dists.end(), [](const auto& a, const auto& b) {
                if (std::isnan(a.first)) return false;
                if (std::isnan(b.first)) return true;
                return a.first < b.first;
            });
            std::vector<int32_t> next_kept(static_cast<size_t>(max_agents));
            int64_t next_sdc = 0;
            for (int64_t i = 0; i < max_agents; ++i) {
                const int64_t old_i = dists[static_cast<size_t>(i)].second;
                next_kept[static_cast<size_t>(i)] = sc.kept_indices[static_cast<size_t>(old_i)];
                if (old_i == sdc_index) next_sdc = i;
            }
            sc.kept_indices.swap(next_kept);
            sdc_index = next_sdc;
            N = max_agents;
        }

        out.N = N;
        out.av_index = std::max<int64_t>(0, sdc_index);
        out.pos.resize(static_cast<size_t>(N * T * 2));
        out.head.resize(static_cast<size_t>(N * T));
        out.vel.resize(static_cast<size_t>(N * T * 2));
        out.valid.resize(static_cast<size_t>(N * T));
        out.atype.resize(static_cast<size_t>(N));
        out.shape.resize(static_cast<size_t>(N * T * 3));

        for (int64_t i = 0; i < N; ++i) {
            const ObjSpan& o = sc.all_objs[static_cast<size_t>(sc.kept_indices[static_cast<size_t>(i)])];
            const int64_t asz = static_cast<int64_t>(o.array_size);
            const int64_t tmax = std::min(asz, T);
            const float* tx = reinterpret_cast<const float*>(o.floats_ptr);
            const float* ty = tx + asz;
            const float* tvx = tx + 3 * asz;
            const float* tvy = tx + 4 * asz;
            const float* thd = tx + 6 * asz;
            const int32_t* tvl = reinterpret_cast<const int32_t*>(o.valid_ptr);

            float* p_dst = out.pos.data() + i * T * 2;
            float* h_dst = out.head.data() + i * T;
            float* v_dst = out.vel.data() + i * T * 2;
            uint8_t* m_dst = out.valid.data() + i * T;
            for (int64_t t = 0; t < tmax; ++t) {
                p_dst[t * 2 + 0] = tx[t];
                p_dst[t * 2 + 1] = ty[t];
                h_dst[t] = thd[t];
                v_dst[t * 2 + 0] = tvx[t];
                v_dst[t * 2 + 1] = tvy[t];
                m_dst[t] = (tvl[t] != 0) ? 1u : 0u;
            }
            if (tmax < T) {
                const size_t tail = static_cast<size_t>(T - tmax);
                std::memset(p_dst + tmax * 2, 0, tail * 2 * sizeof(float));
                std::memset(h_dst + tmax, 0, tail * sizeof(float));
                std::memset(v_dst + tmax * 2, 0, tail * 2 * sizeof(float));
                std::memset(m_dst + tmax, 0, tail);
            }
            out.atype[static_cast<size_t>(i)] = static_cast<int64_t>(o.type - 1);
            float* s_dst = out.shape.data() + i * T * 3;
            for (int64_t t = 0; t < T; ++t) {
                s_dst[t * 3 + 0] = o.width;
                s_dst[t * 3 + 1] = o.length;
                s_dst[t * 3 + 2] = o.height;
            }
        }

        // Scene center (SDC at last historical step)
        const int64_t t_center = num_historical_steps - 1;
        const int64_t sdc_i = std::max<int64_t>(0, std::min<int64_t>(sdc_index, N - 1));
        float cpx = 0.0f, cpy = 0.0f;
        if (out.valid[static_cast<size_t>(sdc_i * T + t_center)]) {
            cpx = out.pos[static_cast<size_t>((sdc_i * T + t_center) * 2 + 0)];
            cpy = out.pos[static_cast<size_t>((sdc_i * T + t_center) * 2 + 1)];
        } else {
            const uint8_t* mv = out.valid.data() + sdc_i * T;
            for (int64_t t = 0; t < T; ++t) {
                if (mv[t]) {
                    cpx = out.pos[static_cast<size_t>((sdc_i * T + t) * 2 + 0)];
                    cpy = out.pos[static_cast<size_t>((sdc_i * T + t) * 2 + 1)];
                    break;
                }
            }
        }
        out.cpx = cpx;
        out.cpy = cpy;

        // Clean agent trajectories in-place (exact match of clean_agent_trajectories_cpu)
        for (int64_t n = 0; n < N; ++n) {
            float* pn = out.pos.data() + n * T * 2;
            float* hn = out.head.data() + n * T;
            float* vn = out.vel.data() + n * T * 2;
            const uint8_t* mn = out.valid.data() + n * T;
            int64_t first_v = -1;
            for (int64_t t = 0; t < T; ++t) {
                if (mn[t]) { first_v = t; break; }
            }
            if (first_v < 0) {
                for (int64_t t = 0; t < T; ++t) {
                    pn[t * 2 + 0] = cpx;
                    pn[t * 2 + 1] = cpy;
                }
                continue;
            }
            const float fx = pn[first_v * 2 + 0], fy = pn[first_v * 2 + 1];
            const float fh = hn[first_v];
            const float fvx = vn[first_v * 2 + 0], fvy = vn[first_v * 2 + 1];
            for (int64_t t = 0; t < first_v; ++t) {
                pn[t * 2 + 0] = fx; pn[t * 2 + 1] = fy;
                hn[t] = fh;
                vn[t * 2 + 0] = fvx; vn[t * 2 + 1] = fvy;
            }
            int64_t last_v = first_v;
            float prev_h = fh;
            float last_raw_h = fh;
            for (int64_t t = first_v + 1; t < T; ++t) {
                if (mn[t]) {
                    last_v = t;
                    const float cur_h_v = hn[t];
                    last_raw_h = cur_h_v;
                    double hdiff = std::fabs(static_cast<double>(static_cast<float>(cur_h_v - prev_h)));
                    const double alt = kTwoPi - hdiff;
                    if (alt < hdiff) hdiff = alt;
                    if (hdiff > 1.0) {
                        hn[t] = prev_h;
                    } else {
                        prev_h = cur_h_v;
                    }
                } else {
                    pn[t * 2 + 0] = pn[last_v * 2 + 0];
                    pn[t * 2 + 1] = pn[last_v * 2 + 1];
                    hn[t] = last_raw_h;
                    vn[t * 2 + 0] = vn[last_v * 2 + 0];
                    vn[t * 2 + 1] = vn[last_v * 2 + 1];
                }
            }
        }

        // Extract uncentered motion matcher inputs BEFORE centering pos
        if (num_tokens > 0) {
            out.cur_x.resize(static_cast<size_t>(num_tokens * N));
            out.cur_y.resize(static_cast<size_t>(num_tokens * N));
            out.cur_h.resize(static_cast<size_t>(num_tokens * N));
            out.v_prev.resize(static_cast<size_t>(num_tokens * N));
            out.prev_pos.resize(static_cast<size_t>(N * 2));
            out.prev_h.resize(static_cast<size_t>(N));
            for (int64_t n = 0; n < N; ++n) {
                const float* pn = out.pos.data() + n * T * 2;
                const float* hn = out.head.data() + n * T;
                const uint8_t* mn = out.valid.data() + n * T;
                out.prev_pos[static_cast<size_t>(n * 2 + 0)] = pn[0];
                out.prev_pos[static_cast<size_t>(n * 2 + 1)] = pn[1];
                out.prev_h[static_cast<size_t>(n)] = hn[0];
                for (int64_t s = 0; s < num_tokens; ++s) {
                    const int64_t t_cur = (s + 1) * shift;
                    const size_t dst_i = static_cast<size_t>(s * N + n);
                    out.cur_x[dst_i] = pn[t_cur * 2 + 0];
                    out.cur_y[dst_i] = pn[t_cur * 2 + 1];
                    out.cur_h[dst_i] = hn[t_cur];
                    out.v_prev[dst_i] = mn[s * shift];
                }
            }
        }

        // Center positions in-place + finalize agent metadata (exact match of finalize_agent_metadata_cpu)
        const int64_t n_pts = N * T;
        float* pos_p = out.pos.data();
        for (int64_t i = 0; i < n_pts; ++i) {
            pos_p[i * 2 + 0] -= cpx;
            pos_p[i * 2 + 1] -= cpy;
        }
        out.tok_val.resize(static_cast<size_t>(N * num_tokens));
        out.cat.resize(static_cast<size_t>(N));
        int64_t pred_cnt = 0;
        std::vector<int64_t> cand_ids;
        cand_ids.reserve(static_cast<size_t>(N));
        for (int64_t n = 0; n < N; ++n) {
            const uint8_t* vn = out.valid.data() + n * T;
            uint8_t* tvn = out.tok_val.data() + n * num_tokens;
            for (int64_t s = 0; s < num_tokens; ++s) {
                tvn[s] = (vn[(s + 1) * shift] && vn[s * shift]) ? 1u : 0u;
            }
            bool has_fut = false;
            if (n != sdc_index) {
                for (int64_t t = num_historical_steps; t < T; ++t) {
                    if (vn[t]) { has_fut = true; break; }
                }
            }
            out.cat[static_cast<size_t>(n)] = has_fut ? 3 : 0;
            if (has_fut) {
                ++pred_cnt;
                cand_ids.push_back(n);
            }
        }
        if (pred_cnt > kMaxPredAgents) {
            const int64_t t_ref = num_historical_steps - 1;
            const float sx = pos_p[(sdc_i * T + t_ref) * 2 + 0];
            const float sy = pos_p[(sdc_i * T + t_ref) * 2 + 1];
            std::vector<std::pair<float, int64_t>> dists(static_cast<size_t>(pred_cnt));
            for (int64_t k = 0; k < pred_cnt; ++k) {
                const int64_t n = cand_ids[static_cast<size_t>(k)];
                const float dx = pos_p[(n * T + t_ref) * 2 + 0] - sx;
                const float dy = pos_p[(n * T + t_ref) * 2 + 1] - sy;
                dists[static_cast<size_t>(k)] = {std::sqrt(dx * dx + dy * dy), n};
                out.cat[static_cast<size_t>(n)] = 0;
            }
            std::stable_sort(dists.begin(), dists.end(),
                [](const auto& a, const auto& b) {
                    if (std::isnan(a.first)) return false;
                    if (std::isnan(b.first)) return true;
                    return a.first < b.first;
                });
            for (int64_t k = 0; k < kMaxPredAgents; ++k) {
                out.cat[static_cast<size_t>(dists[static_cast<size_t>(k)].second)] = 3;
            }
        }
        if (sdc_index >= 0 && sdc_index < N) {
            out.cat[static_cast<size_t>(sdc_index)] = 5;
        }

        // Parse roads directly from buffer and interpolate into pt0 chunks (exact match of interp_roads_prepacked_pt0_cpu)
        sc.road_counts.clear();
        sc.road_rtypes.clear();
        sc.road_pltypes.clear();
        sc.road_counts.reserve(static_cast<size_t>(num_roads));
        sc.road_rtypes.reserve(static_cast<size_t>(num_roads));
        sc.road_pltypes.reserve(static_cast<size_t>(num_roads));
        out.xy6.reserve(2048 * 6);
        out.dx0.reserve(2048);
        out.dy0.reserve(2048);

        int64_t total_chunks = 0;
        for (int32_t r = 0; r < num_roads; ++r) {
            int32_t hdr[4];
            if (!read_ok(hdr, 16)) return;
            const int32_t road_type = hdr[1];
            const int32_t array_size = hdr[3];
            if (array_size < 0) return;
            const size_t nbytes = static_cast<size_t>(array_size) * 4;
            const uint8_t* coords_ptr = p;
            if (!skip_ok(3 * nbytes) || !skip_ok(28)) return;
            int32_t num_exit_lanes = 0;
            if (!read_ok(&num_exit_lanes, 4) || num_exit_lanes < 0) return;
            if (!skip_ok(static_cast<size_t>(num_exit_lanes) * 4)) return;

            int64_t pl_type = -1;
            if (road_type == 4) pl_type = 0;
            else if (road_type == 5) pl_type = 1;
            else if (road_type == 6) pl_type = 2;
            else if (road_type == 8) pl_type = 3;
            if (pl_type < 0) continue;

            const int64_t rv = std::min<int64_t>(road_type, 16);
            const int64_t n_pts = static_cast<int64_t>(array_size);
            if (n_pts < 2) {
                sc.road_counts.push_back(0);
                sc.road_rtypes.push_back(rv);
                sc.road_pltypes.push_back(pl_type);
                continue;
            }
            const float* px = reinterpret_cast<const float*>(coords_ptr);
            const float* py = px + n_pts;
            const int64_t n_seg = n_pts - 1;

            sc.seglen.resize(static_cast<size_t>(n_seg));
            sc.split_indices.clear();
            for (int64_t j = 0; j < n_seg; ++j) {
                const float dx = px[j + 1] - px[j];
                const float dy = py[j + 1] - py[j];
                const float sl = std::sqrt(dx * dx + dy * dy);
                sc.seglen[static_cast<size_t>(j)] = sl;
                bool split = (sl > 10.0f);
                if (!split && j > 0 && sl > 3.0f) {
                    const float hd_cur = std::atan2(dy, dx);
                    const float hd_prev = std::atan2(py[j] - py[j - 1], px[j] - px[j - 1]);
                    const float dh_f = std::fabs(hd_cur - hd_prev);
                    const double dh = std::min(static_cast<double>(dh_f), kTwoPiM - static_cast<double>(dh_f));
                    if (dh > 0.1) split = true;
                }
                if (split) sc.split_indices.push_back(j);
            }

            sc.seg_ranges.clear();
            if (sc.split_indices.empty()) {
                sc.seg_ranges.emplace_back(0, n_pts);
            } else {
                int64_t start = 0;
                for (int64_t si : sc.split_indices) {
                    if (si + 1 - start >= 2) sc.seg_ranges.emplace_back(start, si + 1);
                    start = si + 1;
                }
                if (n_pts - start >= 2) sc.seg_ranges.emplace_back(start, n_pts);
            }

            int64_t road_chunks = 0;
            for (const auto& sr : sc.seg_ranges) {
                const int64_t s0 = sr.first;
                const int64_t s1 = sr.second;
                const int64_t len = s1 - s0;
                bool seg_finite = true;
                for (int64_t k = s0; k < s1; ++k) {
                    if (!std::isfinite(px[k]) || !std::isfinite(py[k])) { seg_finite = false; break; }
                }
                if (!seg_finite) continue;

                sc.dist_along.resize(static_cast<size_t>(len));
                sc.dist_along[0] = 0.0;
                for (int64_t k = 1; k < len; ++k) {
                    sc.dist_along[static_cast<size_t>(k)] =
                        sc.dist_along[static_cast<size_t>(k - 1)] +
                        static_cast<double>(sc.seglen[static_cast<size_t>(s0 + k - 1)]);
                }
                const double total_d = sc.dist_along[static_cast<size_t>(len - 1)];
                if (!std::isfinite(total_d) || total_d < 0.01) continue;

                const double n_ar_d = std::ceil(total_d / kDistance);
                if (!std::isfinite(n_ar_d) || n_ar_d < 0.0 ||
                    n_ar_d >= static_cast<double>(std::numeric_limits<int64_t>::max() - 1)) return;
                int64_t n_strict = static_cast<int64_t>(n_ar_d);
                while (n_strict > 0 && !(static_cast<double>(n_strict - 1) * kDistance < total_d)) {
                    --n_strict;
                }
                while (n_strict >= 2 && (total_d - static_cast<double>(n_strict - 1) * kDistance) < 1e-6 * kDistance) {
                    --n_strict;
                }
                const int64_t m = n_strict + 1;
                if (m < 2) continue;

                int64_t num_full = 0;
                int64_t rem_start = 0;
                if (m >= kPolylineSize + 1) {
                    num_full = (m - (kPolylineSize + 1)) / kPolylineSize + 1;
                    rem_start = num_full * kPolylineSize;
                }
                const int64_t rem_len = m - rem_start;
                const int64_t seg_chunks = num_full + (rem_len >= 3 ? 1 : 0);
                if (seg_chunks == 0) continue;

                const double* da = sc.dist_along.data();
                int64_t j = 0;
                auto eval_pt = [&](int64_t t, float& ox, float& oy) {
                    const double x = (t == m - 1) ? total_d : (static_cast<double>(t) * kDistance);
                    while (j + 1 < len && da[j + 1] <= x) ++j;
                    while (j > 0 && da[j] > x) --j;
                    double rx, ry;
                    if (j >= len - 1 || x == da[len - 1]) {
                        rx = static_cast<double>(px[s0 + len - 1]);
                        ry = static_cast<double>(py[s0 + len - 1]);
                    } else if (x == da[j]) {
                        rx = static_cast<double>(px[s0 + j]);
                        ry = static_cast<double>(py[s0 + j]);
                    } else {
                        const double x0 = da[j];
                        const double x1 = da[j + 1];
                        const double d_x = x1 - x0;
                        const double fx0 = static_cast<double>(px[s0 + j]);
                        const double fx1 = static_cast<double>(px[s0 + j + 1]);
                        const double fy0 = static_cast<double>(py[s0 + j]);
                        const double fy1 = static_cast<double>(py[s0 + j + 1]);
                        const double sx_r = (fx1 - fx0) / d_x;
                        rx = sx_r * (x - x0) + fx0;
                        if (std::isnan(rx)) rx = sx_r * (x - x1) + fx1;
                        const double sy_r = (fy1 - fy0) / d_x;
                        ry = sy_r * (x - x0) + fy0;
                        if (std::isnan(ry)) ry = sy_r * (x - x1) + fy1;
                    }
                    ox = static_cast<float>(rx);
                    oy = static_cast<float>(ry);
                };

                const size_t base_c = static_cast<size_t>(total_chunks + road_chunks);
                out.xy6.resize((base_c + static_cast<size_t>(seg_chunks)) * 6);
                out.dx0.resize(base_c + static_cast<size_t>(seg_chunks));
                out.dy0.resize(base_c + static_cast<size_t>(seg_chunks));
                float* dst_xy = out.xy6.data() + base_c * 6;
                float* dst_dx0 = out.dx0.data() + base_c;
                float* dst_dy0 = out.dy0.data() + base_c;
                int64_t ci = 0;

                float bx = 0.0f, by = 0.0f;
                if (num_full > 0) {
                    constexpr int64_t mid_off = kPolylineSize / 2;
                    constexpr int64_t end_off = kPolylineSize;
                    eval_pt(0, bx, by);
                    for (int64_t k = 0; k < num_full; ++k) {
                        const int64_t base_k = k * kPolylineSize;
                        float x01, y01, mx, my, ex, ey;
                        eval_pt(base_k + 1, x01, y01);
                        eval_pt(base_k + mid_off, mx, my);
                        eval_pt(base_k + end_off, ex, ey);
                        float* d6 = dst_xy + ci * 6;
                        d6[0] = bx; d6[1] = by;
                        d6[2] = mx; d6[3] = my;
                        d6[4] = ex; d6[5] = ey;
                        dst_dx0[ci] = x01 - bx;
                        dst_dy0[ci] = y01 - by;
                        ++ci;
                        bx = ex;
                        by = ey;
                    }
                }
                if (rem_len >= 3) {
                    float x0, y0, x01, y01, mx, my, ex, ey;
                    if (num_full > 0) {
                        x0 = bx; y0 = by;
                    } else {
                        eval_pt(rem_start, x0, y0);
                    }
                    eval_pt(rem_start + 1, x01, y01);
                    eval_pt(rem_start + (rem_len - 1) / 2, mx, my);
                    eval_pt(rem_start + rem_len - 1, ex, ey);
                    float* d6 = dst_xy + ci * 6;
                    d6[0] = x0; d6[1] = y0;
                    d6[2] = mx; d6[3] = my;
                    d6[4] = ex; d6[5] = ey;
                    dst_dx0[ci] = x01 - x0;
                    dst_dy0[ci] = y01 - y0;
                    ++ci;
                }
                road_chunks += seg_chunks;
            }
            sc.road_counts.push_back(road_chunks);
            sc.road_rtypes.push_back(rv);
            sc.road_pltypes.push_back(pl_type);
            total_chunks += road_chunks;
        }

        if (total_chunks == 0) {
            out.pt_empty = true;
            out.M = 1;
        } else {
            out.pt_empty = false;
            out.M = total_chunks;
            out.pt_type.resize(static_cast<size_t>(total_chunks));
            out.pt_pl_type.resize(static_cast<size_t>(total_chunks));
            out.pt_pl_idx.resize(static_cast<size_t>(total_chunks));
            out.pt_pred.resize(static_cast<size_t>(total_chunks));
            out.pt_targ.resize(static_cast<size_t>(total_chunks));
            int64_t cur = 0;
            const int64_t n_kept_roads = static_cast<int64_t>(sc.road_counts.size());
            for (int64_t r = 0; r < n_kept_roads; ++r) {
                const int64_t cnt = sc.road_counts[static_cast<size_t>(r)];
                if (cnt <= 0) continue;
                const int64_t rv = sc.road_rtypes[static_cast<size_t>(r)];
                const int64_t pv = sc.road_pltypes[static_cast<size_t>(r)];
                for (int64_t j = 0; j < cnt; ++j) {
                    const size_t idx = static_cast<size_t>(cur + j);
                    out.pt_type[idx] = rv;
                    out.pt_pl_type[idx] = pv;
                    out.pt_pl_idx[idx] = r;
                    out.pt_pred[idx] = (j + 1 < cnt) ? 1u : 0u;
                    out.pt_targ[idx] = (j > 0) ? 1u : 0u;
                }
                cur += cnt;
            }
        }
        out.ok = true;
    });

    // Prefix sums
    auto fopt = torch::TensorOptions().dtype(torch::kFloat32);
    auto iopt = torch::TensorOptions().dtype(torch::kInt64);
    auto bopt = torch::TensorOptions().dtype(torch::kBool);

    auto agent_ptr = torch::empty({B + 1}, iopt);
    auto pt_ptr = torch::empty({B + 1}, iopt);
    auto av_indices = torch::empty({B}, iopt);
    auto pt_empty = torch::empty({B}, bopt);
    auto ok_mask = torch::empty({B}, bopt);

    int64_t* aptr_p = agent_ptr.data_ptr<int64_t>();
    int64_t* pptr_p = pt_ptr.data_ptr<int64_t>();
    int64_t* av_p = av_indices.data_ptr<int64_t>();
    bool* pemp_p = pt_empty.data_ptr<bool>();
    bool* ok_p = ok_mask.data_ptr<bool>();

    aptr_p[0] = 0;
    pptr_p[0] = 0;
    for (int64_t b = 0; b < B; ++b) {
        const Stage1Scen& s = scens[static_cast<size_t>(b)];
        ok_p[b] = s.ok;
        pemp_p[b] = s.pt_empty;
        av_p[b] = s.ok ? s.av_index : 0;
        aptr_p[b + 1] = aptr_p[b] + (s.ok ? s.N : 0);
        pptr_p[b + 1] = pptr_p[b] + (s.ok ? s.M : 0);
    }
    const int64_t N_tot = aptr_p[B];
    const int64_t M_tot = pptr_p[B];

    auto position = torch::empty({N_tot, T, 2}, fopt);
    auto heading = torch::empty({N_tot, T}, fopt);
    auto velocity = torch::empty({N_tot, T, 2}, fopt);
    auto valid_mask = torch::empty({N_tot, T}, bopt);
    auto agent_type = torch::empty({N_tot}, iopt);
    auto shape = torch::empty({N_tot, T, 3}, fopt);
    auto category = torch::empty({N_tot}, iopt);
    auto agent_valid_mask = torch::empty({N_tot, num_tokens}, bopt);
    auto agent_center_pos = torch::empty({N_tot, 2}, fopt);

    auto cur_x = torch::empty({num_tokens, N_tot}, fopt);
    auto cur_y = torch::empty({num_tokens, N_tot}, fopt);
    auto cur_h = torch::empty({num_tokens, N_tot}, fopt);
    auto valid_prev = torch::empty({num_tokens, N_tot}, bopt);
    auto prev_pos = torch::empty({N_tot, 2}, fopt);
    auto prev_h = torch::empty({N_tot}, fopt);

    auto pt_pos = torch::empty({M_tot, 3}, fopt);
    auto pt_ori = torch::empty({M_tot}, fopt);
    auto pt_raw_xy = torch::empty({M_tot, 3, 2}, fopt);
    auto pt_type = torch::empty({M_tot}, iopt);
    auto pt_pl_type = torch::empty({M_tot}, iopt);
    auto pt_side = torch::empty({M_tot}, iopt);
    auto pt_valid_mask = torch::empty({M_tot}, bopt);
    auto pt_pred_mask = torch::empty({M_tot}, bopt);
    auto pt_target_mask = torch::empty({M_tot}, bopt);
    auto pt_traj_pos = torch::empty({M_tot, 3, 2}, fopt);
    auto pt_pl_idx = torch::empty({M_tot}, iopt);

    std::vector<float> all_dx0(static_cast<size_t>(M_tot));
    std::vector<float> all_dy0(static_cast<size_t>(M_tot));

    float* pos_p = position.data_ptr<float>();
    float* head_p = heading.data_ptr<float>();
    float* vel_p = velocity.data_ptr<float>();
    bool* vm_p = valid_mask.data_ptr<bool>();
    int64_t* at_p = agent_type.data_ptr<int64_t>();
    float* shp_p = shape.data_ptr<float>();
    int64_t* cat_p = category.data_ptr<int64_t>();
    bool* avm_p = agent_valid_mask.data_ptr<bool>();
    float* acp_p = agent_center_pos.data_ptr<float>();

    float* cx_p = cur_x.data_ptr<float>();
    float* cy_p = cur_y.data_ptr<float>();
    float* ch_p = cur_h.data_ptr<float>();
    bool* vp_p = valid_prev.data_ptr<bool>();
    float* pp_p = prev_pos.data_ptr<float>();
    float* ph_p = prev_h.data_ptr<float>();

    float* ptpos_p = pt_pos.data_ptr<float>();
    float* rxy_p = pt_raw_xy.data_ptr<float>();
    int64_t* pty_p = pt_type.data_ptr<int64_t>();
    int64_t* pplt_p = pt_pl_type.data_ptr<int64_t>();
    int64_t* pside_p = pt_side.data_ptr<int64_t>();
    bool* pvm_p = pt_valid_mask.data_ptr<bool>();
    bool* ppred_p = pt_pred_mask.data_ptr<bool>();
    bool* ptarg_p = pt_target_mask.data_ptr<bool>();
    float* ptrj_p = pt_traj_pos.data_ptr<float>();
    int64_t* pplidx_p = pt_pl_idx.data_ptr<int64_t>();

    // Parallel scatter (first-touches output pages across threads)
    bbx_parallel_for_workers(B, n_threads, [&](int64_t b, int64_t) {
        const Stage1Scen& s = scens[static_cast<size_t>(b)];
        if (!s.ok) return;
        const int64_t a0 = aptr_p[b];
        const int64_t N = s.N;
        if (N > 0) {
            std::memcpy(pos_p + a0 * T * 2, s.pos.data(), static_cast<size_t>(N * T * 2) * sizeof(float));
            std::memcpy(head_p + a0 * T, s.head.data(), static_cast<size_t>(N * T) * sizeof(float));
            std::memcpy(vel_p + a0 * T * 2, s.vel.data(), static_cast<size_t>(N * T * 2) * sizeof(float));
            std::memcpy(vm_p + a0 * T, s.valid.data(), static_cast<size_t>(N * T));
            std::memcpy(at_p + a0, s.atype.data(), static_cast<size_t>(N) * sizeof(int64_t));
            std::memcpy(shp_p + a0 * T * 3, s.shape.data(), static_cast<size_t>(N * T * 3) * sizeof(float));
            std::memcpy(cat_p + a0, s.cat.data(), static_cast<size_t>(N) * sizeof(int64_t));
            if (num_tokens > 0) {
                std::memcpy(avm_p + a0 * num_tokens, s.tok_val.data(), static_cast<size_t>(N * num_tokens));
                std::memcpy(pp_p + a0 * 2, s.prev_pos.data(), static_cast<size_t>(N * 2) * sizeof(float));
                std::memcpy(ph_p + a0, s.prev_h.data(), static_cast<size_t>(N) * sizeof(float));
                for (int64_t step = 0; step < num_tokens; ++step) {
                    const int64_t dst_off = step * N_tot + a0;
                    const int64_t src_off = step * N;
                    std::memcpy(cx_p + dst_off, s.cur_x.data() + src_off, static_cast<size_t>(N) * sizeof(float));
                    std::memcpy(cy_p + dst_off, s.cur_y.data() + src_off, static_cast<size_t>(N) * sizeof(float));
                    std::memcpy(ch_p + dst_off, s.cur_h.data() + src_off, static_cast<size_t>(N) * sizeof(float));
                    std::memcpy(vp_p + dst_off, s.v_prev.data() + src_off, static_cast<size_t>(N));
                }
            }
            for (int64_t n = 0; n < N; ++n) {
                acp_p[(a0 + n) * 2 + 0] = s.cpx;
                acp_p[(a0 + n) * 2 + 1] = s.cpy;
            }
        }

        const int64_t m0 = pptr_p[b];
        const int64_t M = s.M;
        if (s.pt_empty) {
            ptpos_p[m0 * 3 + 0] = -s.cpx;
            ptpos_p[m0 * 3 + 1] = -s.cpy;
            ptpos_p[m0 * 3 + 2] = 0.0f;
            std::memset(rxy_p + m0 * 6, 0, 6 * sizeof(float));
            pty_p[m0] = 0;
            pplt_p[m0] = 0;
            pside_p[m0] = 0;
            pvm_p[m0] = true;
            ppred_p[m0] = false;
            ptarg_p[m0] = false;
            float* td = ptrj_p + m0 * 6;
            td[0] = -s.cpx; td[1] = -s.cpy;
            td[2] = -s.cpx; td[3] = -s.cpy;
            td[4] = -s.cpx; td[5] = -s.cpy;
            pplidx_p[m0] = 0;
            all_dx0[static_cast<size_t>(m0)] = 0.0f;
            all_dy0[static_cast<size_t>(m0)] = 0.0f;
        } else if (M > 0) {
            const float* xy_p = s.xy6.data();
            std::memcpy(rxy_p + m0 * 6, xy_p, static_cast<size_t>(M * 6) * sizeof(float));
            std::memcpy(all_dx0.data() + m0, s.dx0.data(), static_cast<size_t>(M) * sizeof(float));
            std::memcpy(all_dy0.data() + m0, s.dy0.data(), static_cast<size_t>(M) * sizeof(float));
            std::memcpy(pty_p + m0, s.pt_type.data(), static_cast<size_t>(M) * sizeof(int64_t));
            std::memcpy(pplt_p + m0, s.pt_pl_type.data(), static_cast<size_t>(M) * sizeof(int64_t));
            std::memcpy(pplidx_p + m0, s.pt_pl_idx.data(), static_cast<size_t>(M) * sizeof(int64_t));
            std::memcpy(ppred_p + m0, s.pt_pred.data(), static_cast<size_t>(M));
            std::memcpy(ptarg_p + m0, s.pt_targ.data(), static_cast<size_t>(M));
            std::memset(pside_p + m0, 0, static_cast<size_t>(M) * sizeof(int64_t));
            std::memset(pvm_p + m0, 1, static_cast<size_t>(M));
            const float cpx = s.cpx, cpy = s.cpy;
            float* dp = ptpos_p + m0 * 3;
            float* dt = ptrj_p + m0 * 6;
            for (int64_t m = 0; m < M; ++m) {
                const float* s6 = xy_p + m * 6;
                const float x0c = s6[0] - cpx, y0c = s6[1] - cpy;
                dp[m * 3 + 0] = x0c;
                dp[m * 3 + 1] = y0c;
                dp[m * 3 + 2] = 0.0f;
                float* d6 = dt + m * 6;
                d6[0] = x0c; d6[1] = y0c;
                d6[2] = s6[2] - cpx; d6[3] = s6[3] - cpy;
                d6[4] = s6[4] - cpx; d6[5] = s6[5] - cpy;
            }
        }
    });

    if (M_tot > 0) {
        auto dy0_t = torch::from_blob(all_dy0.data(), {M_tot}, fopt);
        auto dx0_t = torch::from_blob(all_dx0.data(), {M_tot}, fopt);
        at::atan2_out(pt_ori, dy0_t, dx0_t);
        float* ori_p = pt_ori.data_ptr<float>();
        for (int64_t b = 0; b < B; ++b) {
            if (ok_p[b] && pemp_p[b]) {
                ori_p[pptr_p[b]] = 0.0f;
            }
        }
    }

    return {
        position, heading, velocity, valid_mask, agent_type, shape, category,
        agent_valid_mask, agent_center_pos,
        cur_x, cur_y, cur_h, valid_prev, prev_pos, prev_h,
        pt_pos, pt_ori, pt_raw_xy, pt_type, pt_pl_type, pt_side,
        pt_valid_mask, pt_pred_mask, pt_target_mask, pt_traj_pos, pt_pl_idx,
        agent_ptr, pt_ptr, av_indices, pt_empty, ok_mask
    };
}

// Parallel C++ closed-loop SMART map + GT history preloader.
// Extracts uncentered road token geometry (bit-exact match of map_tokenizer.tokenize_roads)
// and compact GT object history [0..T_hist-1] for ALL objects in B .bin files in parallel.
std::vector<torch::Tensor> smart_load_closed_loop_maps_stage1_cpu(
        const std::vector<std::string>& filepaths,
        int64_t T_hist,
        int64_t num_workers) {
    TORCH_CHECK(T_hist >= 1, "T_hist must be >= 1");
    const int64_t B = static_cast<int64_t>(filepaths.size());
    const int64_t n_threads = std::max<int64_t>(1, std::min<int64_t>(num_workers, std::max<int64_t>(1, B)));

    struct MapScen {
        bool ok = false;
        bool pt_empty = false;
        int64_t N_obj = 0;
        int64_t M = 0;
        std::vector<float> ox, oy, oh, ow, ol;
        std::vector<uint8_t> ov;
        std::vector<float> xy6, dx0, dy0;
        std::vector<int64_t> pt_type, pt_pl_type, pt_pl_idx;
        std::vector<uint8_t> pt_pred, pt_targ;
    };
    struct ThreadScratch {
        std::vector<uint8_t> buf;
        std::vector<float> seglen;
        std::vector<int64_t> split_indices;
        std::vector<std::pair<int64_t, int64_t>> seg_ranges;
        std::vector<double> dist_along;
        std::vector<int64_t> road_counts, road_rtypes, road_pltypes;
    };

    std::vector<MapScen> scens(static_cast<size_t>(B));
    std::vector<ThreadScratch> scratches(static_cast<size_t>(n_threads));
    constexpr double kDistance = 0.5;
    constexpr int64_t kPolylineSize = 10;
    constexpr double kTwoPiM = 2.0 * M_PI;

    bbx_parallel_for_workers(B, n_threads, [&](int64_t b, int64_t tid) {
        MapScen& out = scens[static_cast<size_t>(b)];
        ThreadScratch& sc = scratches[static_cast<size_t>(tid)];
        const std::string& filepath = filepaths[static_cast<size_t>(b)];

        FILE* f = std::fopen(filepath.c_str(), "rb");
        if (!f) return;
        if (std::fseek(f, 0, SEEK_END) != 0) { std::fclose(f); return; }
        const long fsize_l = std::ftell(f);
        if (fsize_l <= 0) { std::fclose(f); return; }
        std::rewind(f);
        sc.buf.resize(static_cast<size_t>(fsize_l));
        const size_t nread = std::fread(sc.buf.data(), 1, sc.buf.size(), f);
        std::fclose(f);
        if (nread != sc.buf.size()) return;

        const uint8_t* p = sc.buf.data();
        const uint8_t* end = p + sc.buf.size();
        auto read_ok = [&](void* dst, size_t n) -> bool {
            if (static_cast<size_t>(end - p) < n) return false;
            std::memcpy(dst, p, n);
            p += n;
            return true;
        };
        auto skip_ok = [&](size_t n) -> bool {
            if (static_cast<size_t>(end - p) < n) return false;
            p += n;
            return true;
        };

        int32_t sdc_track_index = 0, num_tracks = 0;
        if (!read_ok(&sdc_track_index, 4) || !read_ok(&num_tracks, 4) || num_tracks < 0) return;
        if (!skip_ok(static_cast<size_t>(num_tracks) * 4)) return;
        int32_t num_objects = 0, num_roads = 0;
        if (!read_ok(&num_objects, 4) || !read_ok(&num_roads, 4) || num_objects < 0 || num_roads < 0) return;

        out.N_obj = num_objects;
        out.ox.assign(static_cast<size_t>(num_objects * T_hist), -10000.0f);
        out.oy.assign(static_cast<size_t>(num_objects * T_hist), -10000.0f);
        out.oh.assign(static_cast<size_t>(num_objects * T_hist), 0.0f);
        out.ov.assign(static_cast<size_t>(num_objects * T_hist), 0u);
        out.ow.resize(static_cast<size_t>(num_objects));
        out.ol.resize(static_cast<size_t>(num_objects));

        for (int32_t i = 0; i < num_objects; ++i) {
            int32_t hdr[4];
            if (!read_ok(hdr, 16)) return;
            const int32_t array_size = hdr[3];
            if (array_size < 0) return;
            const size_t nbytes = static_cast<size_t>(array_size) * 4;
            const uint8_t* floats_ptr = p;
            if (!skip_ok(7 * nbytes)) return;
            const uint8_t* valid_ptr = p;
            if (!skip_ok(nbytes)) return;
            float dims[6];
            int32_t flags[2];
            if (!read_ok(dims, 24) || !read_ok(flags, 8)) return;
            const int32_t num_exit_lanes = flags[1];
            if (num_exit_lanes < 0 || !skip_ok(static_cast<size_t>(num_exit_lanes) * 4)) return;

            out.ow[static_cast<size_t>(i)] = dims[0];
            out.ol[static_cast<size_t>(i)] = dims[1];
            const int64_t tmax = std::min<int64_t>(array_size, T_hist);
            const float* tx = reinterpret_cast<const float*>(floats_ptr);
            const float* ty = tx + array_size;
            const float* thd = tx + 6 * static_cast<size_t>(array_size);
            const int32_t* tvl = reinterpret_cast<const int32_t*>(valid_ptr);
            float* dx = out.ox.data() + static_cast<size_t>(i) * static_cast<size_t>(T_hist);
            float* dy = out.oy.data() + static_cast<size_t>(i) * static_cast<size_t>(T_hist);
            float* dh = out.oh.data() + static_cast<size_t>(i) * static_cast<size_t>(T_hist);
            uint8_t* dv = out.ov.data() + static_cast<size_t>(i) * static_cast<size_t>(T_hist);
            for (int64_t t = 0; t < tmax; ++t) {
                if (tvl[t]) {
                    dx[t] = tx[t];
                    dy[t] = ty[t];
                    dh[t] = thd[t];
                    dv[t] = 1u;
                }
            }
        }

        // Parse & interpolate roads identically to tokenize_roads
        sc.road_counts.clear();
        sc.road_rtypes.clear();
        sc.road_pltypes.clear();
        sc.road_counts.reserve(static_cast<size_t>(num_roads));
        sc.road_rtypes.reserve(static_cast<size_t>(num_roads));
        sc.road_pltypes.reserve(static_cast<size_t>(num_roads));
        out.xy6.reserve(2048 * 6);
        out.dx0.reserve(2048);
        out.dy0.reserve(2048);

        int64_t total_chunks = 0;
        for (int32_t r = 0; r < num_roads; ++r) {
            int32_t hdr[4];
            if (!read_ok(hdr, 16)) return;
            const int32_t road_type = hdr[1];
            const int32_t array_size = hdr[3];
            if (array_size < 0) return;
            const size_t nbytes = static_cast<size_t>(array_size) * 4;
            const uint8_t* coords_ptr = p;
            if (!skip_ok(3 * nbytes) || !skip_ok(28)) return;
            int32_t num_exit_lanes = 0;
            if (!read_ok(&num_exit_lanes, 4) || num_exit_lanes < 0) return;
            if (!skip_ok(static_cast<size_t>(num_exit_lanes) * 4)) return;

            int64_t pl_type = -1;
            if (road_type == 4) pl_type = 0;
            else if (road_type == 5) pl_type = 1;
            else if (road_type == 6) pl_type = 2;
            else if (road_type == 8) pl_type = 3;
            if (pl_type < 0) continue;

            const int64_t rv = std::min<int64_t>(road_type, 16);
            const int64_t n_pts = static_cast<int64_t>(array_size);
            if (n_pts < 2) {
                sc.road_counts.push_back(0);
                sc.road_rtypes.push_back(rv);
                sc.road_pltypes.push_back(pl_type);
                continue;
            }
            const float* px = reinterpret_cast<const float*>(coords_ptr);
            const float* py = px + n_pts;
            const int64_t n_seg = n_pts - 1;
            sc.seglen.resize(static_cast<size_t>(n_seg));
            sc.split_indices.clear();
            for (int64_t j = 0; j < n_seg; ++j) {
                const float dx = px[j + 1] - px[j];
                const float dy = py[j + 1] - py[j];
                const float sl = std::sqrt(dx * dx + dy * dy);
                sc.seglen[static_cast<size_t>(j)] = sl;
                bool split = (sl > 10.0f);
                if (!split && j > 0 && sl > 3.0f) {
                    const float hd_cur = std::atan2(dy, dx);
                    const float hd_prev = std::atan2(py[j] - py[j - 1], px[j] - px[j - 1]);
                    const float dh_f = std::fabs(hd_cur - hd_prev);
                    const double dh = std::min(static_cast<double>(dh_f), kTwoPiM - static_cast<double>(dh_f));
                    if (dh > 0.1) split = true;
                }
                if (split) sc.split_indices.push_back(j);
            }
            sc.seg_ranges.clear();
            if (sc.split_indices.empty()) {
                sc.seg_ranges.emplace_back(0, n_pts);
            } else {
                int64_t start = 0;
                for (int64_t si : sc.split_indices) {
                    if (si + 1 - start >= 2) sc.seg_ranges.emplace_back(start, si + 1);
                    start = si + 1;
                }
                if (n_pts - start >= 2) sc.seg_ranges.emplace_back(start, n_pts);
            }
            int64_t road_chunks = 0;
            for (const auto& sr : sc.seg_ranges) {
                const int64_t s0 = sr.first, s1 = sr.second, len = s1 - s0;
                bool seg_finite = true;
                for (int64_t k = s0; k < s1; ++k) {
                    if (!std::isfinite(px[k]) || !std::isfinite(py[k])) { seg_finite = false; break; }
                }
                if (!seg_finite) continue;
                sc.dist_along.resize(static_cast<size_t>(len));
                sc.dist_along[0] = 0.0;
                for (int64_t k = 1; k < len; ++k) {
                    sc.dist_along[static_cast<size_t>(k)] =
                        sc.dist_along[static_cast<size_t>(k - 1)] +
                        static_cast<double>(sc.seglen[static_cast<size_t>(s0 + k - 1)]);
                }
                const double total_d = sc.dist_along[static_cast<size_t>(len - 1)];
                if (!std::isfinite(total_d) || total_d < 0.01) continue;
                const double n_ar_d = std::ceil(total_d / kDistance);
                if (!std::isfinite(n_ar_d) || n_ar_d < 0.0 ||
                    n_ar_d >= static_cast<double>(std::numeric_limits<int64_t>::max() - 1)) return;
                int64_t n_strict = static_cast<int64_t>(n_ar_d);
                while (n_strict > 0 && !(static_cast<double>(n_strict - 1) * kDistance < total_d)) --n_strict;
                while (n_strict >= 2 && (total_d - static_cast<double>(n_strict - 1) * kDistance) < 1e-6 * kDistance) --n_strict;
                const int64_t m = n_strict + 1;
                if (m < 2) continue;

                int64_t num_full = 0, rem_start = 0;
                if (m >= kPolylineSize + 1) {
                    num_full = (m - (kPolylineSize + 1)) / kPolylineSize + 1;
                    rem_start = num_full * kPolylineSize;
                }
                const int64_t rem_len = m - rem_start;
                const int64_t seg_chunks = num_full + (rem_len >= 3 ? 1 : 0);
                if (seg_chunks == 0) continue;

                const double* da = sc.dist_along.data();
                int64_t j = 0;
                auto eval_pt = [&](int64_t t, float& ox, float& oy) {
                    const double x = (t == m - 1) ? total_d : (static_cast<double>(t) * kDistance);
                    while (j + 1 < len && da[j + 1] <= x) ++j;
                    while (j > 0 && da[j] > x) --j;
                    double rx, ry;
                    if (j >= len - 1 || x == da[len - 1]) {
                        rx = static_cast<double>(px[s0 + len - 1]);
                        ry = static_cast<double>(py[s0 + len - 1]);
                    } else if (x == da[j]) {
                        rx = static_cast<double>(px[s0 + j]);
                        ry = static_cast<double>(py[s0 + j]);
                    } else {
                        const double x0 = da[j], x1 = da[j + 1], d_x = x1 - x0;
                        const double fx0 = static_cast<double>(px[s0 + j]);
                        const double fx1 = static_cast<double>(px[s0 + j + 1]);
                        const double fy0 = static_cast<double>(py[s0 + j]);
                        const double fy1 = static_cast<double>(py[s0 + j + 1]);
                        const double sx_r = (fx1 - fx0) / d_x;
                        rx = sx_r * (x - x0) + fx0;
                        if (std::isnan(rx)) rx = sx_r * (x - x1) + fx1;
                        const double sy_r = (fy1 - fy0) / d_x;
                        ry = sy_r * (x - x0) + fy0;
                        if (std::isnan(ry)) ry = sy_r * (x - x1) + fy1;
                    }
                    ox = static_cast<float>(rx);
                    oy = static_cast<float>(ry);
                };

                const size_t base_c = static_cast<size_t>(total_chunks + road_chunks);
                out.xy6.resize((base_c + static_cast<size_t>(seg_chunks)) * 6);
                out.dx0.resize(base_c + static_cast<size_t>(seg_chunks));
                out.dy0.resize(base_c + static_cast<size_t>(seg_chunks));
                float* dst_xy = out.xy6.data() + base_c * 6;
                float* dst_dx0 = out.dx0.data() + base_c;
                float* dst_dy0 = out.dy0.data() + base_c;
                int64_t ci = 0;
                float bx = 0.0f, by = 0.0f;
                if (num_full > 0) {
                    constexpr int64_t mid_off = kPolylineSize / 2;
                    constexpr int64_t end_off = kPolylineSize;
                    eval_pt(0, bx, by);
                    for (int64_t k = 0; k < num_full; ++k) {
                        const int64_t base_k = k * kPolylineSize;
                        float x01, y01, mx, my, ex, ey;
                        eval_pt(base_k + 1, x01, y01);
                        eval_pt(base_k + mid_off, mx, my);
                        eval_pt(base_k + end_off, ex, ey);
                        float* d6 = dst_xy + ci * 6;
                        d6[0] = bx; d6[1] = by; d6[2] = mx; d6[3] = my; d6[4] = ex; d6[5] = ey;
                        dst_dx0[ci] = x01 - bx;
                        dst_dy0[ci] = y01 - by;
                        ++ci;
                        bx = ex; by = ey;
                    }
                }
                if (rem_len >= 3) {
                    float x0, y0, x01, y01, mx, my, ex, ey;
                    if (num_full > 0) { x0 = bx; y0 = by; } else { eval_pt(rem_start, x0, y0); }
                    eval_pt(rem_start + 1, x01, y01);
                    eval_pt(rem_start + (rem_len - 1) / 2, mx, my);
                    eval_pt(rem_start + rem_len - 1, ex, ey);
                    float* d6 = dst_xy + ci * 6;
                    d6[0] = x0; d6[1] = y0; d6[2] = mx; d6[3] = my; d6[4] = ex; d6[5] = ey;
                    dst_dx0[ci] = x01 - x0;
                    dst_dy0[ci] = y01 - y0;
                    ++ci;
                }
                road_chunks += seg_chunks;
            }
            sc.road_counts.push_back(road_chunks);
            sc.road_rtypes.push_back(rv);
            sc.road_pltypes.push_back(pl_type);
            total_chunks += road_chunks;
        }
        if (total_chunks == 0) {
            out.pt_empty = true;
            out.M = 1;
        } else {
            out.pt_empty = false;
            out.M = total_chunks;
            out.pt_type.resize(static_cast<size_t>(total_chunks));
            out.pt_pl_type.resize(static_cast<size_t>(total_chunks));
            out.pt_pl_idx.resize(static_cast<size_t>(total_chunks));
            out.pt_pred.resize(static_cast<size_t>(total_chunks));
            out.pt_targ.resize(static_cast<size_t>(total_chunks));
            int64_t cur = 0;
            const int64_t n_kept_roads = static_cast<int64_t>(sc.road_counts.size());
            for (int64_t r = 0; r < n_kept_roads; ++r) {
                const int64_t cnt = sc.road_counts[static_cast<size_t>(r)];
                if (cnt <= 0) continue;
                const int64_t rv = sc.road_rtypes[static_cast<size_t>(r)];
                const int64_t pv = sc.road_pltypes[static_cast<size_t>(r)];
                for (int64_t j = 0; j < cnt; ++j) {
                    const size_t idx = static_cast<size_t>(cur + j);
                    out.pt_type[idx] = rv;
                    out.pt_pl_type[idx] = pv;
                    out.pt_pl_idx[idx] = r;
                    out.pt_pred[idx] = (j + 1 < cnt) ? 1u : 0u;
                    out.pt_targ[idx] = (j > 0) ? 1u : 0u;
                }
                cur += cnt;
            }
        }
        out.ok = true;
    });

    auto fopt = torch::TensorOptions().dtype(torch::kFloat32);
    auto iopt = torch::TensorOptions().dtype(torch::kInt64);
    auto bopt = torch::TensorOptions().dtype(torch::kBool);

    auto obj_ptr = torch::empty({B + 1}, iopt);
    auto pt_ptr = torch::empty({B + 1}, iopt);
    auto pt_empty = torch::empty({B}, bopt);
    auto ok_mask = torch::empty({B}, bopt);
    int64_t* optr_p = obj_ptr.data_ptr<int64_t>();
    int64_t* pptr_p = pt_ptr.data_ptr<int64_t>();
    bool* pemp_p = pt_empty.data_ptr<bool>();
    bool* ok_p = ok_mask.data_ptr<bool>();
    optr_p[0] = 0;
    pptr_p[0] = 0;
    for (int64_t b = 0; b < B; ++b) {
        const MapScen& s = scens[static_cast<size_t>(b)];
        ok_p[b] = s.ok;
        pemp_p[b] = s.pt_empty;
        optr_p[b + 1] = optr_p[b] + (s.ok ? s.N_obj : 0);
        pptr_p[b + 1] = pptr_p[b] + (s.ok ? s.M : 0);
    }
    const int64_t O_tot = optr_p[B];
    const int64_t M_tot = pptr_p[B];

    auto obj_x = torch::empty({O_tot, T_hist}, fopt);
    auto obj_y = torch::empty({O_tot, T_hist}, fopt);
    auto obj_h = torch::empty({O_tot, T_hist}, fopt);
    auto obj_v = torch::empty({O_tot, T_hist}, bopt);
    auto obj_w = torch::empty({O_tot}, fopt);
    auto obj_l = torch::empty({O_tot}, fopt);

    auto pt_pos = torch::empty({M_tot, 3}, fopt);
    auto pt_ori = torch::empty({M_tot}, fopt);
    auto pt_traj_pos = torch::empty({M_tot, 3, 2}, fopt);
    auto pt_type = torch::empty({M_tot}, iopt);
    auto pt_pl_type = torch::empty({M_tot}, iopt);
    auto pt_side = torch::empty({M_tot}, iopt);
    auto pt_valid_mask = torch::empty({M_tot}, bopt);
    auto pt_pred_mask = torch::empty({M_tot}, bopt);
    auto pt_target_mask = torch::empty({M_tot}, bopt);
    auto pt_pl_idx = torch::empty({M_tot}, iopt);

    std::vector<float> all_dx0(static_cast<size_t>(M_tot));
    std::vector<float> all_dy0(static_cast<size_t>(M_tot));

    float* ox_p = obj_x.data_ptr<float>();
    float* oy_p = obj_y.data_ptr<float>();
    float* oh_p = obj_h.data_ptr<float>();
    bool* ov_p = obj_v.data_ptr<bool>();
    float* ow_p = obj_w.data_ptr<float>();
    float* ol_p = obj_l.data_ptr<float>();

    float* ptpos_p = pt_pos.data_ptr<float>();
    float* ptrj_p = pt_traj_pos.data_ptr<float>();
    int64_t* pty_p = pt_type.data_ptr<int64_t>();
    int64_t* pplt_p = pt_pl_type.data_ptr<int64_t>();
    int64_t* pside_p = pt_side.data_ptr<int64_t>();
    bool* pvm_p = pt_valid_mask.data_ptr<bool>();
    bool* ppred_p = pt_pred_mask.data_ptr<bool>();
    bool* ptarg_p = pt_target_mask.data_ptr<bool>();
    int64_t* pplidx_p = pt_pl_idx.data_ptr<int64_t>();

    bbx_parallel_for_workers(B, n_threads, [&](int64_t b, int64_t) {
        const MapScen& s = scens[static_cast<size_t>(b)];
        if (!s.ok) return;
        const int64_t o0 = optr_p[b];
        if (s.N_obj > 0) {
            const size_t nt = static_cast<size_t>(s.N_obj * T_hist);
            std::memcpy(ox_p + o0 * T_hist, s.ox.data(), nt * sizeof(float));
            std::memcpy(oy_p + o0 * T_hist, s.oy.data(), nt * sizeof(float));
            std::memcpy(oh_p + o0 * T_hist, s.oh.data(), nt * sizeof(float));
            std::memcpy(ov_p + o0 * T_hist, s.ov.data(), nt);
            std::memcpy(ow_p + o0, s.ow.data(), static_cast<size_t>(s.N_obj) * sizeof(float));
            std::memcpy(ol_p + o0, s.ol.data(), static_cast<size_t>(s.N_obj) * sizeof(float));
        }
        const int64_t m0 = pptr_p[b];
        const int64_t M = s.M;
        if (s.pt_empty) {
            ptpos_p[m0 * 3 + 0] = 0.0f; ptpos_p[m0 * 3 + 1] = 0.0f; ptpos_p[m0 * 3 + 2] = 0.0f;
            std::memset(ptrj_p + m0 * 6, 0, 6 * sizeof(float));
            all_dx0[static_cast<size_t>(m0)] = 1.0f;
            all_dy0[static_cast<size_t>(m0)] = 0.0f;
            pty_p[m0] = 0; pplt_p[m0] = 0; pside_p[m0] = 0;
            pvm_p[m0] = false; ppred_p[m0] = false; ptarg_p[m0] = false;
            pplidx_p[m0] = 0;
        } else {
            const float* xy_p = s.xy6.data();
            std::memcpy(ptrj_p + m0 * 6, xy_p, static_cast<size_t>(M * 6) * sizeof(float));
            std::memcpy(all_dx0.data() + m0, s.dx0.data(), static_cast<size_t>(M) * sizeof(float));
            std::memcpy(all_dy0.data() + m0, s.dy0.data(), static_cast<size_t>(M) * sizeof(float));
            std::memcpy(pty_p + m0, s.pt_type.data(), static_cast<size_t>(M) * sizeof(int64_t));
            std::memcpy(pplt_p + m0, s.pt_pl_type.data(), static_cast<size_t>(M) * sizeof(int64_t));
            std::memset(pside_p + m0, 0, static_cast<size_t>(M) * sizeof(int64_t));
            std::memset(pvm_p + m0, 1, static_cast<size_t>(M));
            std::memcpy(ppred_p + m0, s.pt_pred.data(), static_cast<size_t>(M));
            std::memcpy(ptarg_p + m0, s.pt_targ.data(), static_cast<size_t>(M));
            std::memcpy(pplidx_p + m0, s.pt_pl_idx.data(), static_cast<size_t>(M) * sizeof(int64_t));
            float* dp = ptpos_p + m0 * 3;
            for (int64_t m = 0; m < M; ++m) {
                dp[m * 3 + 0] = xy_p[m * 6 + 0];
                dp[m * 3 + 1] = xy_p[m * 6 + 1];
                dp[m * 3 + 2] = 0.0f;
            }
        }
    });

    if (M_tot > 0) {
        auto dy0_t = torch::from_blob(all_dy0.data(), {M_tot}, fopt);
        auto dx0_t = torch::from_blob(all_dx0.data(), {M_tot}, fopt);
        at::atan2_out(pt_ori, dy0_t, dx0_t);
        float* ori_p = pt_ori.data_ptr<float>();
        for (int64_t b = 0; b < B; ++b) {
            if (ok_p[b] && pemp_p[b]) ori_p[pptr_p[b]] = 0.0f;
        }
    }

    return {
        obj_x, obj_y, obj_h, obj_v, obj_w, obj_l, obj_ptr,
        pt_pos, pt_ori, pt_traj_pos, pt_type, pt_pl_type, pt_side,
        pt_valid_mask, pt_pred_mask, pt_target_mask, pt_pl_idx,
        pt_ptr, pt_empty, ok_mask
    };
}

// Fused multi-threaded C++ closed-loop SMART agent feature + token-input builder.
// Matches SMARTPlanner._build_hetero_data() bit-for-bit across K >= 1 maps and directly
// emits collated Batch-ready agent tensors (eliminating Python loops & Batch.from_data_list).
std::vector<torch::Tensor> smart_build_closed_loop_stage1_cpu(
        torch::Tensor hist_pos,           // (N_all, T_hist, 2) float32
        torch::Tensor hist_head,          // (N_all, T_hist) float32
        torch::Tensor hist_vel,           // (N_all, T_hist, 2) float32
        torch::Tensor hist_valid,         // (N_all, T_hist) bool
        torch::Tensor hist_width,         // (N_all,) float32
        torch::Tensor hist_length,        // (N_all,) float32
        torch::Tensor hist_atype,         // (N_all,) int32
        torch::Tensor map_agent_offsets,  // (K + 1,) int64
        torch::Tensor ego_local_indices,  // (K,) int64
        int64_t T_hist,
        int64_t T_future,
        int64_t shift,
        int64_t num_workers) {
    TORCH_CHECK(hist_pos.device().is_cpu() && hist_head.device().is_cpu() &&
                hist_vel.device().is_cpu() && hist_valid.device().is_cpu() &&
                hist_width.device().is_cpu() && hist_length.device().is_cpu() &&
                hist_atype.device().is_cpu() && map_agent_offsets.device().is_cpu() &&
                ego_local_indices.device().is_cpu(),
                "smart_build_closed_loop_stage1_cpu expects CPU tensors");
    TORCH_CHECK(T_hist >= 1 && T_future >= 0 && shift >= 1,
                "smart_build_closed_loop_stage1_cpu requires T_hist >= 1, T_future >= 0, shift >= 1");
    auto hp_c = hist_pos.to(torch::kFloat32).contiguous();
    auto hh_c = hist_head.to(torch::kFloat32).contiguous();
    auto hv_c = hist_vel.to(torch::kFloat32).contiguous();
    auto hm_c = hist_valid.to(torch::kBool).contiguous();
    auto hw_c = hist_width.to(torch::kFloat32).contiguous();
    auto hl_c = hist_length.to(torch::kFloat32).contiguous();
    auto ha_c = hist_atype.to(torch::kInt32).contiguous();
    auto off_c = map_agent_offsets.to(torch::kInt64).contiguous();
    auto ego_c = ego_local_indices.to(torch::kInt64).contiguous();

    TORCH_CHECK(hp_c.dim() == 3 && hp_c.size(1) == T_hist && hp_c.size(2) == 2,
                "hist_pos must have shape (N_all, T_hist, 2)");
    const int64_t N_all = hp_c.size(0);
    TORCH_CHECK(hh_c.dim() == 2 && hh_c.size(0) == N_all && hh_c.size(1) == T_hist,
                "hist_head must have shape (N_all, T_hist)");
    TORCH_CHECK(hv_c.dim() == 3 && hv_c.size(0) == N_all && hv_c.size(1) == T_hist && hv_c.size(2) == 2,
                "hist_vel must have shape (N_all, T_hist, 2)");
    TORCH_CHECK(hm_c.dim() == 2 && hm_c.size(0) == N_all && hm_c.size(1) == T_hist,
                "hist_valid must have shape (N_all, T_hist)");
    TORCH_CHECK(hw_c.dim() == 1 && hw_c.size(0) == N_all &&
                hl_c.dim() == 1 && hl_c.size(0) == N_all &&
                ha_c.dim() == 1 && ha_c.size(0) == N_all,
                "hist_width/length/atype must have shape (N_all,)");
    TORCH_CHECK(off_c.dim() == 1 && off_c.size(0) >= 1, "map_agent_offsets must be 1D with length K+1");
    const int64_t K = off_c.size(0) - 1;
    TORCH_CHECK(ego_c.dim() == 1 && ego_c.size(0) == K, "ego_local_indices must have length K");
    const int64_t* off_chk = off_c.data_ptr<int64_t>();
    TORCH_CHECK(off_chk[0] >= 0 && off_chk[K] <= N_all, "map_agent_offsets out of range");
    for (int64_t k = 0; k < K; ++k) {
        TORCH_CHECK(off_chk[k] <= off_chk[k + 1], "map_agent_offsets must be non-decreasing");
    }
    const int64_t T = T_hist + T_future;
    const int64_t num_tokens = (T - 1) / shift;
    const int64_t num_ht = (T_hist - 1) / shift;
    const int64_t* off_p = off_c.data_ptr<int64_t>();
    const int64_t* ego_p = ego_c.data_ptr<int64_t>();
    const float* hp_p = hp_c.data_ptr<float>();
    const float* hh_p = hh_c.data_ptr<float>();
    const float* hv_p = hv_c.data_ptr<float>();
    const bool* hm_p = hm_c.data_ptr<bool>();
    const float* hw_p = hw_c.data_ptr<float>();
    const float* hl_p = hl_c.data_ptr<float>();
    const int32_t* ha_p = ha_c.data_ptr<int32_t>();

    auto fopt = torch::TensorOptions().dtype(torch::kFloat32);
    auto iopt = torch::TensorOptions().dtype(torch::kInt64);
    auto bopt = torch::TensorOptions().dtype(torch::kBool);

    // Pass 1: filter currently_valid (forcing ego_idx_full true) -> prefix sums
    auto batch_ptr = torch::empty({K + 1}, iopt);
    auto av_indices = torch::empty({K}, iopt);
    auto center_pos = torch::empty({K, 2}, fopt);
    int64_t* bptr_p = batch_ptr.data_ptr<int64_t>();
    int64_t* av_p = av_indices.data_ptr<int64_t>();
    float* cp_p = center_pos.data_ptr<float>();

    std::vector<int64_t> kept_global;
    std::vector<int64_t> kept_local;
    kept_global.reserve(static_cast<size_t>(off_p[K]));
    kept_local.reserve(static_cast<size_t>(off_p[K]));
    bptr_p[0] = 0;
    for (int64_t k = 0; k < K; ++k) {
        const int64_t a0 = off_p[k];
        const int64_t a1 = off_p[k + 1];
        const int64_t N = a1 - a0;
        const int64_t ego_loc = (N > 0 && ego_p[k] >= 0 && ego_p[k] < N) ? ego_p[k] : 0;
        int64_t ego_filtered = 0;
        for (int64_t i = 0; i < N; ++i) {
            const int64_t g = a0 + i;
            if (i == ego_loc || hm_p[g * T_hist + (T_hist - 1)]) {
                if (i == ego_loc) ego_filtered = static_cast<int64_t>(kept_global.size()) - bptr_p[k];
                kept_global.push_back(g);
                kept_local.push_back(i);
            }
        }
        av_p[k] = ego_filtered;
        bptr_p[k + 1] = static_cast<int64_t>(kept_global.size());
    }

    const int64_t M_tot = bptr_p[K];
    auto valid_agent_map = torch::empty({M_tot}, iopt);
    auto agent_batch = torch::empty({M_tot}, iopt);
    auto position = torch::empty({M_tot, T, 2}, fopt);
    auto heading = torch::empty({M_tot, T}, fopt);
    auto velocity = torch::empty({M_tot, T, 2}, fopt);
    auto valid_mask = torch::zeros({M_tot, T}, bopt);
    auto agent_type = torch::empty({M_tot}, iopt);
    auto shape = torch::zeros({M_tot, T, 3}, fopt);
    auto category = torch::full({M_tot}, 3, iopt);
    auto agent_valid_mask = torch::zeros({M_tot, num_tokens}, bopt);
    auto token_pos = torch::empty({M_tot, num_tokens, 2}, fopt);
    auto token_heading = torch::empty({M_tot, num_tokens}, fopt);
    auto agent_center_pos = torch::empty({M_tot, 2}, fopt);

    auto cur_x = torch::empty({num_ht, M_tot}, fopt);
    auto cur_y = torch::empty({num_ht, M_tot}, fopt);
    auto cur_h = torch::empty({num_ht, M_tot}, fopt);
    auto valid_prev = torch::empty({num_ht, M_tot}, bopt);
    auto prev_pos = torch::empty({M_tot, 2}, fopt);
    auto prev_h = torch::empty({M_tot}, fopt);
    auto raw_hist_pos = torch::empty({M_tot, num_ht, 2}, fopt);
    auto raw_hist_head = torch::empty({M_tot, num_ht}, fopt);

    if (M_tot == 0) {
        return {
            position, heading, velocity, valid_mask, agent_type, shape, category,
            agent_valid_mask, token_pos, token_heading,
            agent_batch, batch_ptr, av_indices, center_pos, agent_center_pos, valid_agent_map,
            cur_x, cur_y, cur_h, valid_prev, prev_pos, prev_h, raw_hist_pos, raw_hist_head
        };
    }

    int64_t* vam_p = valid_agent_map.data_ptr<int64_t>();
    int64_t* ab_p = agent_batch.data_ptr<int64_t>();
    float* pos_p = position.data_ptr<float>();
    float* head_p = heading.data_ptr<float>();
    float* vel_p = velocity.data_ptr<float>();
    bool* vm_p = valid_mask.data_ptr<bool>();
    int64_t* at_p = agent_type.data_ptr<int64_t>();
    float* shp_p = shape.data_ptr<float>();
    int64_t* cat_p = category.data_ptr<int64_t>();
    bool* avm_p = agent_valid_mask.data_ptr<bool>();
    float* tpos_p = token_pos.data_ptr<float>();
    float* thead_p = token_heading.data_ptr<float>();
    float* acp_p = agent_center_pos.data_ptr<float>();
    float* cx_p = cur_x.data_ptr<float>();
    float* cy_p = cur_y.data_ptr<float>();
    float* ch_p = cur_h.data_ptr<float>();
    bool* vp_p = valid_prev.data_ptr<bool>();
    float* pp_p = prev_pos.data_ptr<float>();
    float* ph_p = prev_h.data_ptr<float>();
    float* rhp_p = raw_hist_pos.data_ptr<float>();
    float* rhh_p = raw_hist_head.data_ptr<float>();

    constexpr double kTwoPi = 2.0 * M_PI;
    const int64_t n_threads = std::max<int64_t>(1, std::min<int64_t>(num_workers, std::max<int64_t>(1, K)));

    bbx_parallel_for_workers(K, n_threads, [&](int64_t k, int64_t) {
        const int64_t m0 = bptr_p[k];
        const int64_t m1 = bptr_p[k + 1];
        if (m0 >= m1) {
            cp_p[k * 2 + 0] = 0.0f;
            cp_p[k * 2 + 1] = 0.0f;
            return;
        }
        const int64_t ego_m = m0 + av_p[k];
        cat_p[ego_m] = 5;

        // Pass A: copy history, back-fill, forward-fill, clean heading jumps (exact smart.py order)
        for (int64_t m = m0; m < m1; ++m) {
            const int64_t g = kept_global[static_cast<size_t>(m)];
            vam_p[m] = kept_local[static_cast<size_t>(m)];
            ab_p[m] = k;

            int32_t raw_t = ha_p[g] - 1;
            if (raw_t < 0) raw_t = 0;
            else if (raw_t > 2) raw_t = 2;
            at_p[m] = static_cast<int64_t>(raw_t);

            const float w = hw_p[g];
            const float l = hl_p[g];
            float* sp = shp_p + m * T * 3;
            for (int64_t t = 0; t < T; ++t) {
                sp[t * 3 + 0] = w;
                sp[t * 3 + 1] = l;
            }

            float* mp = pos_p + m * T * 2;
            float* mh = head_p + m * T;
            float* mv = vel_p + m * T * 2;
            bool* mm = vm_p + m * T;

            const float* src_p = hp_p + g * T_hist * 2;
            const float* src_h = hh_p + g * T_hist;
            const float* src_v = hv_p + g * T_hist * 2;
            const bool* src_m = hm_p + g * T_hist;

            // Record raw pre-fill global pos/heading at historical shift boundaries for >2.0m codebook fallback
            for (int64_t hti = 0; hti < num_ht; ++hti) {
                const int64_t st = (hti + 1) * shift;
                rhp_p[(m * num_ht + hti) * 2 + 0] = src_p[st * 2 + 0];
                rhp_p[(m * num_ht + hti) * 2 + 1] = src_p[st * 2 + 1];
                rhh_p[m * num_ht + hti] = src_h[st];
            }

            int64_t first_v = -1;
            for (int64_t t = 0; t < T_hist; ++t) {
                mm[t] = src_m[t];
                if (first_v < 0 && src_m[t]) first_v = t;
            }
            if (first_v < 0) {
                // Match smart.py: when valid_mask[i] has no True entries, preserve raw
                // historical values in [0..T_hist) and leave future [T_hist..T) zeroed.
                std::memcpy(mp, src_p, static_cast<size_t>(T_hist * 2) * sizeof(float));
                std::memset(mp + T_hist * 2, 0, static_cast<size_t>(T_future * 2) * sizeof(float));
                std::memcpy(mh, src_h, static_cast<size_t>(T_hist) * sizeof(float));
                std::memset(mh + T_hist, 0, static_cast<size_t>(T_future) * sizeof(float));
                std::memcpy(mv, src_v, static_cast<size_t>(T_hist * 2) * sizeof(float));
                std::memset(mv + T_hist * 2, 0, static_cast<size_t>(T_future * 2) * sizeof(float));
            } else {
                // Back-fill before first_v, forward-fill across 0..T-1
                float lx = src_p[first_v * 2 + 0], ly = src_p[first_v * 2 + 1];
                float lh = src_h[first_v];
                float lvx = src_v[first_v * 2 + 0], lvy = src_v[first_v * 2 + 1];
                for (int64_t t = 0; t < first_v; ++t) {
                    mp[t * 2 + 0] = lx; mp[t * 2 + 1] = ly;
                    mh[t] = lh;
                    mv[t * 2 + 0] = lvx; mv[t * 2 + 1] = lvy;
                }
                for (int64_t t = first_v; t < T_hist; ++t) {
                    if (mm[t]) {
                        lx = src_p[t * 2 + 0]; ly = src_p[t * 2 + 1];
                        lh = src_h[t];
                        lvx = src_v[t * 2 + 0]; lvy = src_v[t * 2 + 1];
                    }
                    mp[t * 2 + 0] = lx; mp[t * 2 + 1] = ly;
                    mh[t] = lh;
                    mv[t * 2 + 0] = lvx; mv[t * 2 + 1] = lvy;
                }
                for (int64_t t = T_hist; t < T; ++t) {
                    mp[t * 2 + 0] = lx; mp[t * 2 + 1] = ly;
                    mh[t] = lh;
                    mv[t * 2 + 0] = lvx; mv[t * 2 + 1] = lvy;
                }
                // Heading jump cleaning (>1.0 rad) over valid historical steps (matches smart.py lines 549-560)
                float prev_clean_h = mh[first_v];
                for (int64_t t = first_v + 1; t < T_hist; ++t) {
                    if (!mm[t]) continue;
                    const float cur_hv = mh[t];
                    double hdiff = std::fmod(std::fabs(static_cast<double>(cur_hv) - static_cast<double>(prev_clean_h)), kTwoPi);
                    const double alt = kTwoPi - hdiff;
                    if (alt < hdiff) hdiff = alt;
                    if (hdiff > 1.0) {
                        mh[t] = prev_clean_h;
                    } else {
                        prev_clean_h = cur_hv;
                    }
                }
            }

            // Prepare uncentered motion-tokenizer inputs before centering
            pp_p[m * 2 + 0] = mp[0];
            pp_p[m * 2 + 1] = mp[1];
            ph_p[m] = mh[0];
            for (int64_t hti = 0; hti < num_ht; ++hti) {
                const int64_t st = (hti + 1) * shift;
                cx_p[hti * M_tot + m] = mp[st * 2 + 0];
                cy_p[hti * M_tot + m] = mp[st * 2 + 1];
                ch_p[hti * M_tot + m] = mh[st];
                vp_p[hti * M_tot + m] = mm[hti * shift];
            }
        }

        // Scene center: ego at T_hist - 1
        const float cpx = pos_p[(ego_m * T + (T_hist - 1)) * 2 + 0];
        const float cpy = pos_p[(ego_m * T + (T_hist - 1)) * 2 + 1];
        cp_p[k * 2 + 0] = cpx;
        cp_p[k * 2 + 1] = cpy;

        // Pass B: center positions, populate fallback token_pos/token_heading, and agent_valid_mask
        for (int64_t m = m0; m < m1; ++m) {
            acp_p[m * 2 + 0] = cpx;
            acp_p[m * 2 + 1] = cpy;
            float* mp = pos_p + m * T * 2;
            const float* mh = head_p + m * T;
            const bool* mm = vm_p + m * T;
            for (int64_t t = 0; t < T; ++t) {
                mp[t * 2 + 0] -= cpx;
                mp[t * 2 + 1] -= cpy;
            }
            float* tp = tpos_p + m * num_tokens * 2;
            float* th = thead_p + m * num_tokens;
            bool* avm = avm_p + m * num_tokens;
            for (int64_t ti = 0; ti < num_tokens; ++ti) {
                const int64_t st = (ti + 1) * shift;
                const int64_t st_prev = ti * shift;
                tp[ti * 2 + 0] = mp[st * 2 + 0];
                tp[ti * 2 + 1] = mp[st * 2 + 1];
                th[ti] = mh[st];
                avm[ti] = (mm[st] && mm[st_prev]);
            }
        }
    });

    return {
        position, heading, velocity, valid_mask, agent_type, shape, category,
        agent_valid_mask, token_pos, token_heading,
        agent_batch, batch_ptr, av_indices, center_pos, agent_center_pos, valid_agent_map,
        cur_x, cur_y, cur_h, valid_prev, prev_pos, prev_h, raw_hist_pos, raw_hist_head
    };
}

// Applies exact >max_quant_err codebook fallback and centers historical token_pos in-place.
void smart_build_closed_loop_finalize_cpu(
        torch::Tensor token_pos,            // (M_tot, num_tokens, 2) float32 in/out
        torch::Tensor token_heading,        // (M_tot, num_tokens) float32 in/out
        torch::Tensor matched_global_pos,   // (M_tot, num_ht, 2) float32
        torch::Tensor matched_global_head,  // (M_tot, num_ht) float32
        torch::Tensor raw_hist_pos,         // (M_tot, num_ht, 2) float32
        torch::Tensor raw_hist_head,        // (M_tot, num_ht) float32
        torch::Tensor agent_center_pos,     // (M_tot, 2) float32
        double max_quant_err,
        int64_t num_workers) {
    TORCH_CHECK(token_pos.device().is_cpu() && token_heading.device().is_cpu() &&
                matched_global_pos.device().is_cpu() && matched_global_head.device().is_cpu() &&
                raw_hist_pos.device().is_cpu() && raw_hist_head.device().is_cpu() &&
                agent_center_pos.device().is_cpu(),
                "smart_build_closed_loop_finalize_cpu expects CPU tensors");
    TORCH_CHECK(token_pos.scalar_type() == torch::kFloat32 && token_pos.is_contiguous() &&
                token_pos.dim() == 3 && token_pos.size(2) == 2,
                "token_pos must be contiguous float32 (M_tot, num_tokens, 2)");
    TORCH_CHECK(token_heading.scalar_type() == torch::kFloat32 && token_heading.is_contiguous() &&
                token_heading.dim() == 2 && token_heading.size(0) == token_pos.size(0) &&
                token_heading.size(1) == token_pos.size(1),
                "token_heading must be contiguous float32 (M_tot, num_tokens)");
    auto mgp_c = matched_global_pos.to(torch::kFloat32).contiguous();
    auto mgh_c = matched_global_head.to(torch::kFloat32).contiguous();
    auto rhp_c = raw_hist_pos.to(torch::kFloat32).contiguous();
    auto rhh_c = raw_hist_head.to(torch::kFloat32).contiguous();
    auto acp_c = agent_center_pos.to(torch::kFloat32).contiguous();

    const int64_t M_tot = token_pos.size(0);
    const int64_t num_tokens = token_pos.size(1);
    TORCH_CHECK(mgp_c.dim() == 3 && mgp_c.size(0) == M_tot && mgp_c.size(2) == 2 &&
                mgh_c.dim() == 2 && mgh_c.size(0) == M_tot && mgh_c.size(1) == mgp_c.size(1) &&
                rhp_c.dim() == 3 && rhp_c.size(0) == M_tot && rhp_c.size(1) == mgp_c.size(1) && rhp_c.size(2) == 2 &&
                rhh_c.dim() == 2 && rhh_c.size(0) == M_tot && rhh_c.size(1) == mgp_c.size(1) &&
                acp_c.dim() == 2 && acp_c.size(0) == M_tot && acp_c.size(1) == 2,
                "smart_build_closed_loop_finalize_cpu tensor shape mismatch");
    const int64_t num_ht = std::min<int64_t>(mgp_c.size(1), num_tokens);
    if (M_tot == 0 || num_ht == 0) return;

    float* tp_p = token_pos.data_ptr<float>();
    float* th_p = token_heading.data_ptr<float>();
    const float* mgp_p = mgp_c.data_ptr<float>();
    const float* mgh_p = mgh_c.data_ptr<float>();
    const float* rhp_p = rhp_c.data_ptr<float>();
    const float* rhh_p = rhh_c.data_ptr<float>();
    const float* acp_p = acp_c.data_ptr<float>();
    const float max_err_f = static_cast<float>(max_quant_err);

    bbx_parallel_for_chunks(M_tot, num_workers, 64, [&](int64_t m0, int64_t m1, int64_t) {
        for (int64_t m = m0; m < m1; ++m) {
            const float cpx = acp_p[m * 2 + 0];
            const float cpy = acp_p[m * 2 + 1];
            for (int64_t hti = 0; hti < num_ht; ++hti) {
                const float rx = rhp_p[(m * num_ht + hti) * 2 + 0];
                const float ry = rhp_p[(m * num_ht + hti) * 2 + 1];
                const float mx = mgp_p[(m * num_ht + hti) * 2 + 0];
                const float my = mgp_p[(m * num_ht + hti) * 2 + 1];
                const float dx = rx - mx;
                const float dy = ry - my;
                const float err = std::sqrt(dx * dx + dy * dy);
                if (err > max_err_f) {
                    tp_p[(m * num_tokens + hti) * 2 + 0] = rx - cpx;
                    tp_p[(m * num_tokens + hti) * 2 + 1] = ry - cpy;
                    th_p[m * num_tokens + hti] = rhh_p[m * num_ht + hti];
                } else {
                    tp_p[(m * num_tokens + hti) * 2 + 0] = mx - cpx;
                    tp_p[(m * num_tokens + hti) * 2 + 1] = my - cpy;
                    th_p[m * num_tokens + hti] = mgh_p[m * num_ht + hti];
                }
            }
        }
    });
}

// Parallel map coordinate centering from pre-concatenated immutable chunk map slab.
std::tuple<torch::Tensor, torch::Tensor> smart_center_map_batch_cpu(
        torch::Tensor src_pt_pos,       // (P_tot, 3) float32
        torch::Tensor src_pt_traj_pos,  // (P_tot, 3, 2) float32
        torch::Tensor pt_ptr,           // (K + 1,) int64
        torch::Tensor center_pos,       // (K, 2) float32
        int64_t num_workers) {
    TORCH_CHECK(src_pt_pos.device().is_cpu() && src_pt_traj_pos.device().is_cpu() &&
                pt_ptr.device().is_cpu() && center_pos.device().is_cpu(),
                "smart_center_map_batch_cpu expects CPU tensors");
    auto sp_c = src_pt_pos.to(torch::kFloat32).contiguous();
    auto st_c = src_pt_traj_pos.to(torch::kFloat32).contiguous();
    auto pp_c = pt_ptr.to(torch::kInt64).contiguous();
    auto cp_c = center_pos.to(torch::kFloat32).contiguous();

    TORCH_CHECK(sp_c.dim() == 2 && sp_c.size(1) == 3, "src_pt_pos must have shape (P_tot, 3)");
    const int64_t P_tot = sp_c.size(0);
    TORCH_CHECK(st_c.dim() == 3 && st_c.size(0) == P_tot && st_c.size(1) == 3 && st_c.size(2) == 2,
                "src_pt_traj_pos must have shape (P_tot, 3, 2)");
    TORCH_CHECK(pp_c.dim() == 1 && pp_c.size(0) >= 1, "pt_ptr must be 1D with length K+1");
    const int64_t K = pp_c.size(0) - 1;
    TORCH_CHECK(cp_c.dim() == 2 && cp_c.size(0) == K && cp_c.size(1) == 2,
                "center_pos must have shape (K, 2)");
    const int64_t* pp_chk = pp_c.data_ptr<int64_t>();
    for (int64_t k = 0; k < K; ++k) {
        TORCH_CHECK(pp_chk[k] >= 0 && pp_chk[k] <= pp_chk[k + 1] && pp_chk[k + 1] <= P_tot,
                    "pt_ptr bounds out of range");
    }
    auto dst_pos = torch::empty_like(sp_c);
    auto dst_traj = torch::empty_like(st_c);
    if (P_tot == 0 || K <= 0) return {dst_pos, dst_traj};

    const float* sp = sp_c.data_ptr<float>();
    const float* st = st_c.data_ptr<float>();
    const int64_t* pp = pp_c.data_ptr<int64_t>();
    const float* cp = cp_c.data_ptr<float>();
    float* dp = dst_pos.data_ptr<float>();
    float* dt = dst_traj.data_ptr<float>();

    const int64_t n_threads = std::max<int64_t>(1, std::min<int64_t>(num_workers, K));
    bbx_parallel_for_workers(K, n_threads, [&](int64_t k, int64_t) {
        const int64_t p0 = pp[k], p1 = pp[k + 1];
        const float cx = cp[k * 2 + 0];
        const float cy = cp[k * 2 + 1];
        for (int64_t p = p0; p < p1; ++p) {
            dp[p * 3 + 0] = sp[p * 3 + 0] - cx;
            dp[p * 3 + 1] = sp[p * 3 + 1] - cy;
            dp[p * 3 + 2] = sp[p * 3 + 2];
            const float* s6 = st + p * 6;
            float* d6 = dt + p * 6;
            d6[0] = s6[0] - cx; d6[1] = s6[1] - cy;
            d6[2] = s6[2] - cx; d6[3] = s6[3] - cy;
            d6[4] = s6[4] - cx; d6[5] = s6[5] - cy;
        }
    });
    return {dst_pos, dst_traj};
}

// Multi-threaded 3-slab (float32 / int64 / bool) tensor collation with adjacent-span
// coalescing and 128-byte alignment for zero-fragmentation 3-transfer GPU H2D.
// group_modes[g]: 0 = cat dim 0, 1 = stack 0D, 2 = single tensor copy as-is.
// Returns {slab_f32, slab_i64, slab_bool, view_0, ..., view_{G-1}}.
std::vector<torch::Tensor> collate_tensors_3slab_cpu(
        const std::vector<torch::Tensor>& flat_tensors,
        const std::vector<int64_t>& group_lens,
        const std::vector<int64_t>& group_modes,
        int64_t num_workers) {
    const int64_t G = static_cast<int64_t>(group_lens.size());
    TORCH_CHECK(static_cast<int64_t>(group_modes.size()) == G,
                "group_modes length mismatch");
    int64_t expected_total = 0;
    for (int64_t g = 0; g < G; ++g) {
        TORCH_CHECK(group_lens[static_cast<size_t>(g)] >= 1, "group_lens must be >= 1");
        expected_total += group_lens[static_cast<size_t>(g)];
    }
    TORCH_CHECK(static_cast<int64_t>(flat_tensors.size()) == expected_total,
                "flat_tensors size mismatch");

    auto align_up = [](int64_t v, int64_t a) -> int64_t {
        return (v + a - 1) & ~(a - 1);
    };

    struct GroupMeta {
        int slab_id = 0; // 0=f32, 1=i64, 2=bool
        int64_t elem_off = 0;
        int64_t out_numel = 0;
        std::vector<int64_t> out_shape;
    };
    struct CopySpan {
        const uint8_t* src;
        int slab_id;
        size_t dst_byte_off;
        size_t nbytes;
    };

    std::vector<torch::Tensor> contig_keep;
    contig_keep.reserve(static_cast<size_t>(expected_total));
    std::vector<GroupMeta> metas(static_cast<size_t>(G));
    std::vector<CopySpan> spans;
    spans.reserve(static_cast<size_t>(expected_total));

    int64_t slab_elems[3] = {0, 0, 0};
    constexpr int64_t kAlignElems[3] = {32, 16, 128}; // 128 bytes each
    constexpr size_t kElemBytes[3] = {4, 8, 1};

    int64_t cursor = 0;
    for (int64_t g = 0; g < G; ++g) {
        const int64_t glen = group_lens[static_cast<size_t>(g)];
        const int64_t mode = group_modes[static_cast<size_t>(g)];
        const torch::Tensor& t0 = flat_tensors[static_cast<size_t>(cursor)];
        TORCH_CHECK(t0.device().is_cpu(), "collate_tensors_3slab_cpu expects CPU tensors");
        int sid = -1;
        if (t0.scalar_type() == torch::kFloat32) sid = 0;
        else if (t0.scalar_type() == torch::kInt64) sid = 1;
        else if (t0.scalar_type() == torch::kBool) sid = 2;
        else TORCH_CHECK(false, "collate_tensors_3slab_cpu only supports float32/int64/bool");

        GroupMeta& gm = metas[static_cast<size_t>(g)];
        gm.slab_id = sid;
        slab_elems[sid] = align_up(slab_elems[sid], kAlignElems[sid]);
        gm.elem_off = slab_elems[sid];

        int64_t cur_elem = gm.elem_off;
        if (mode == 2) {
            TORCH_CHECK(glen == 1, "mode=2 requires group_len == 1");
            torch::Tensor tc = t0.is_contiguous() ? t0 : t0.contiguous();
            contig_keep.push_back(tc);
            gm.out_shape.assign(tc.sizes().begin(), tc.sizes().end());
            gm.out_numel = tc.numel();
            const size_t nb = static_cast<size_t>(gm.out_numel) * kElemBytes[sid];
            if (nb > 0) {
                spans.push_back({
                    reinterpret_cast<const uint8_t*>(tc.data_ptr()),
                    sid,
                    static_cast<size_t>(cur_elem) * kElemBytes[sid],
                    nb,
                });
            }
            cur_elem += gm.out_numel;
        } else if (mode == 1) {
            gm.out_shape = {glen};
            gm.out_numel = glen;
            for (int64_t i = 0; i < glen; ++i) {
                const torch::Tensor& ti = flat_tensors[static_cast<size_t>(cursor + i)];
                TORCH_CHECK(ti.device().is_cpu() && ti.scalar_type() == t0.scalar_type() && ti.dim() == 0,
                            "mode=1 expects 0D CPU tensors of matching dtype");
                torch::Tensor tc = ti.is_contiguous() ? ti : ti.contiguous();
                contig_keep.push_back(tc);
                const uint8_t* sp = reinterpret_cast<const uint8_t*>(tc.data_ptr());
                const size_t dst_b = static_cast<size_t>(cur_elem) * kElemBytes[sid];
                const size_t nb = kElemBytes[sid];
                if (!spans.empty() && spans.back().slab_id == sid &&
                    spans.back().src + spans.back().nbytes == sp &&
                    spans.back().dst_byte_off + spans.back().nbytes == dst_b) {
                    spans.back().nbytes += nb;
                } else {
                    spans.push_back({sp, sid, dst_b, nb});
                }
                cur_elem += 1;
            }
        } else {
            TORCH_CHECK(t0.dim() >= 1, "mode=0 expects >=1D tensors");
            const int64_t ndim = t0.dim();
            gm.out_shape.resize(static_cast<size_t>(ndim));
            gm.out_shape[0] = 0;
            int64_t row_elems = 1;
            for (int64_t d = 1; d < ndim; ++d) {
                gm.out_shape[static_cast<size_t>(d)] = t0.size(d);
                row_elems *= t0.size(d);
            }
            int64_t total_rows = 0;
            for (int64_t i = 0; i < glen; ++i) {
                const torch::Tensor& ti = flat_tensors[static_cast<size_t>(cursor + i)];
                TORCH_CHECK(ti.device().is_cpu() && ti.scalar_type() == t0.scalar_type() && ti.dim() == ndim,
                            "mode=0 dtype/ndim mismatch");
                for (int64_t d = 1; d < ndim; ++d) {
                    TORCH_CHECK(ti.size(d) == gm.out_shape[static_cast<size_t>(d)],
                                "mode=0 trailing shape mismatch");
                }
                torch::Tensor tc = ti.is_contiguous() ? ti : ti.contiguous();
                contig_keep.push_back(tc);
                const int64_t rows = tc.size(0);
                const int64_t ne = rows * row_elems;
                const size_t nb = static_cast<size_t>(ne) * kElemBytes[sid];
                if (nb > 0) {
                    const uint8_t* sp = reinterpret_cast<const uint8_t*>(tc.data_ptr());
                    const size_t dst_b = static_cast<size_t>(cur_elem) * kElemBytes[sid];
                    if (!spans.empty() && spans.back().slab_id == sid &&
                        spans.back().src + spans.back().nbytes == sp &&
                        spans.back().dst_byte_off + spans.back().nbytes == dst_b) {
                        spans.back().nbytes += nb;
                    } else {
                        spans.push_back({sp, sid, dst_b, nb});
                    }
                }
                total_rows += rows;
                cur_elem += ne;
            }
            gm.out_shape[0] = total_rows;
            gm.out_numel = total_rows * row_elems;
        }

        slab_elems[sid] = cur_elem;
        cursor += glen;
    }

    auto slab_f32 = torch::empty({slab_elems[0]}, torch::TensorOptions().dtype(torch::kFloat32));
    auto slab_i64 = torch::empty({slab_elems[1]}, torch::TensorOptions().dtype(torch::kInt64));
    auto slab_bool = torch::empty({slab_elems[2]}, torch::TensorOptions().dtype(torch::kBool));
    uint8_t* slab_ptrs[3] = {
        reinterpret_cast<uint8_t*>(slab_f32.data_ptr()),
        reinterpret_cast<uint8_t*>(slab_i64.data_ptr()),
        reinterpret_cast<uint8_t*>(slab_bool.data_ptr()),
    };

    // Split large spans into <= 256 KB parallel tasks for balanced multi-core page fault & memcpy
    constexpr size_t kChunkBytes = 256u * 1024u;
    std::vector<CopySpan> tasks;
    tasks.reserve(spans.size() + 128);
    size_t total_bytes = 0;
    for (const auto& sp : spans) {
        total_bytes += sp.nbytes;
        if (sp.nbytes <= kChunkBytes) {
            tasks.push_back(sp);
        } else {
            for (size_t off = 0; off < sp.nbytes; off += kChunkBytes) {
                const size_t cnt = std::min(kChunkBytes, sp.nbytes - off);
                tasks.push_back({sp.src + off, sp.slab_id, sp.dst_byte_off + off, cnt});
            }
        }
    }

    const int64_t eff_w = (total_bytes >= 512u * 1024u)
        ? std::max<int64_t>(1, std::min<int64_t>(num_workers, 8))
        : 1;
    bbx_parallel_for_workers(static_cast<int64_t>(tasks.size()), eff_w, [&](int64_t idx, int64_t) {
        const CopySpan& t = tasks[static_cast<size_t>(idx)];
        std::memcpy(slab_ptrs[t.slab_id] + t.dst_byte_off, t.src, t.nbytes);
    });

    std::vector<torch::Tensor> result;
    result.reserve(static_cast<size_t>(3 + G));
    result.push_back(slab_f32);
    result.push_back(slab_i64);
    result.push_back(slab_bool);
    const torch::Tensor* slabs[3] = {&slab_f32, &slab_i64, &slab_bool};
    for (int64_t g = 0; g < G; ++g) {
        const GroupMeta& gm = metas[static_cast<size_t>(g)];
        result.push_back(slabs[gm.slab_id]->narrow(0, gm.elem_off, gm.out_numel).view(gm.out_shape));
    }
    return result;
}

// Single-pass fused closed-loop SMART builder (Stage1 + MotionKdTree token matching +
// >max_quant_err fallback + scene centering + optional map centering) directly from
// time-major (T_cap, N_all) history buffers with zero intermediate tensors or Python copies.
BBX_NO_FMA std::vector<torch::Tensor> smart_build_closed_loop_fused_cpu(
        torch::Tensor hist_x,             // (T_cap, N_all) float32
        torch::Tensor hist_y,             // (T_cap, N_all) float32
        torch::Tensor hist_h,             // (T_cap, N_all) float32
        torch::Tensor hist_vx,            // (T_cap, N_all) float32
        torch::Tensor hist_vy,            // (T_cap, N_all) float32
        torch::Tensor hist_valid,         // (T_cap, N_all) bool
        torch::Tensor hist_width,         // (N_all,) float32
        torch::Tensor hist_length,        // (N_all,) float32
        torch::Tensor hist_atype,         // (N_all,) int32
        torch::Tensor slot_ag_starts,     // (K,) int64
        torch::Tensor slot_ag_ends,       // (K,) int64
        torch::Tensor ego_local_indices,  // (K,) int64
        int64_t src_s,
        int64_t T_hist,
        int64_t T_future,
        int64_t shift,
        int64_t handle_veh,
        int64_t handle_ped,
        int64_t handle_cyc,
        double max_quant_err,
        torch::Tensor master_pt_pos,      // (P_all, 3) float32 or empty
        torch::Tensor master_pt_traj,     // (P_all, 3, 2) float32 or empty
        torch::Tensor slot_pt_starts,     // (K,) int64 or empty
        torch::Tensor slot_pt_ends,       // (K,) int64 or empty
        int64_t num_workers) {
    TORCH_CHECK(hist_x.device().is_cpu() && hist_y.device().is_cpu() && hist_h.device().is_cpu() &&
                hist_vx.device().is_cpu() && hist_vy.device().is_cpu() && hist_valid.device().is_cpu() &&
                hist_width.device().is_cpu() && hist_length.device().is_cpu() && hist_atype.device().is_cpu() &&
                slot_ag_starts.device().is_cpu() && slot_ag_ends.device().is_cpu() &&
                ego_local_indices.device().is_cpu() && master_pt_pos.device().is_cpu() &&
                master_pt_traj.device().is_cpu() && slot_pt_starts.device().is_cpu() &&
                slot_pt_ends.device().is_cpu(),
                "smart_build_closed_loop_fused_cpu expects CPU tensors");
    TORCH_CHECK(T_hist >= 1 && T_future >= 0 && shift >= 1 && src_s >= 0,
                "smart_build_closed_loop_fused_cpu invalid T_hist/T_future/shift/src_s");
    auto hx_c = hist_x.to(torch::kFloat32).contiguous();
    auto hy_c = hist_y.to(torch::kFloat32).contiguous();
    auto hh_c = hist_h.to(torch::kFloat32).contiguous();
    auto hvx_c = hist_vx.to(torch::kFloat32).contiguous();
    auto hvy_c = hist_vy.to(torch::kFloat32).contiguous();
    auto hm_c = hist_valid.to(torch::kBool).contiguous();
    auto hw_c = hist_width.to(torch::kFloat32).contiguous();
    auto hl_c = hist_length.to(torch::kFloat32).contiguous();
    auto ha_c = hist_atype.to(torch::kInt32).contiguous();
    auto ag_s_c = slot_ag_starts.to(torch::kInt64).contiguous();
    auto ag_e_c = slot_ag_ends.to(torch::kInt64).contiguous();
    auto ego_c = ego_local_indices.to(torch::kInt64).contiguous();

    TORCH_CHECK(hx_c.dim() == 2 && hy_c.sizes() == hx_c.sizes() && hh_c.sizes() == hx_c.sizes() &&
                hvx_c.sizes() == hx_c.sizes() && hvy_c.sizes() == hx_c.sizes() && hm_c.sizes() == hx_c.sizes(),
                "time-major history tensors must share 2D shape (T_cap, N_all)");
    const int64_t T_cap = hx_c.size(0);
    const int64_t N_all = hx_c.size(1);
    TORCH_CHECK(src_s + T_hist <= T_cap, "src_s + T_hist exceeds T_cap");
    TORCH_CHECK(hw_c.dim() == 1 && hw_c.size(0) == N_all &&
                hl_c.dim() == 1 && hl_c.size(0) == N_all &&
                ha_c.dim() == 1 && ha_c.size(0) == N_all,
                "hist_width/length/atype must have shape (N_all,)");
    TORCH_CHECK(ag_s_c.dim() == 1 && ag_e_c.dim() == 1 && ego_c.dim() == 1 &&
                ag_s_c.size(0) == ag_e_c.size(0) && ag_s_c.size(0) == ego_c.size(0),
                "slot_ag_starts/ends/ego_local_indices must be 1D with equal length K");
    const int64_t K = ag_s_c.size(0);
    const int64_t* ag_s_p = ag_s_c.data_ptr<int64_t>();
    const int64_t* ag_e_p = ag_e_c.data_ptr<int64_t>();
    const int64_t* ego_p = ego_c.data_ptr<int64_t>();
    int64_t est_agents = 0;
    for (int64_t k = 0; k < K; ++k) {
        TORCH_CHECK(ag_s_p[k] >= 0 && ag_s_p[k] <= ag_e_p[k] && ag_e_p[k] <= N_all,
                    "slot_ag_starts/ends out of range");
        est_agents += (ag_e_p[k] - ag_s_p[k]);
    }

    const int64_t T = T_hist + T_future;
    const int64_t num_tokens = (T - 1) / shift;
    const int64_t num_ht = (T_hist - 1) / shift;

    std::shared_ptr<const MotionKdTree> trees[3];
    if (num_ht > 0) {
        trees[0] = get_motion_kd_by_handle(handle_veh, -1);
        trees[1] = get_motion_kd_by_handle(handle_ped, -1);
        trees[2] = get_motion_kd_by_handle(handle_cyc, -1);
        TORCH_CHECK(trees[0] && trees[1] && trees[2] &&
                    trees[0]->K > 0 && trees[1]->K > 0 && trees[2]->K > 0,
                    "smart_build_closed_loop_fused_cpu requires prepared handles for veh/ped/cyc");
    }

    const bool do_map = (master_pt_pos.numel() > 0 && slot_pt_starts.numel() == K && slot_pt_ends.numel() == K);
    auto mpp_c = do_map ? master_pt_pos.to(torch::kFloat32).contiguous() : torch::empty({0, 3}, torch::kFloat32);
    auto mpt_c = do_map ? master_pt_traj.to(torch::kFloat32).contiguous() : torch::empty({0, 3, 2}, torch::kFloat32);
    auto pt_s_c = do_map ? slot_pt_starts.to(torch::kInt64).contiguous() : torch::empty({0}, torch::kInt64);
    auto pt_e_c = do_map ? slot_pt_ends.to(torch::kInt64).contiguous() : torch::empty({0}, torch::kInt64);
    std::vector<int64_t> out_pt_ptr_v;
    int64_t P_out = 0;
    if (do_map) {
        TORCH_CHECK(mpp_c.dim() == 2 && mpp_c.size(1) == 3 &&
                    mpt_c.dim() == 3 && mpt_c.size(0) == mpp_c.size(0) &&
                    mpt_c.size(1) == 3 && mpt_c.size(2) == 2,
                    "master_pt_pos/traj shape mismatch");
        const int64_t P_all = mpp_c.size(0);
        const int64_t* ps_p = pt_s_c.data_ptr<int64_t>();
        const int64_t* pe_p = pt_e_c.data_ptr<int64_t>();
        out_pt_ptr_v.resize(static_cast<size_t>(K + 1));
        out_pt_ptr_v[0] = 0;
        for (int64_t k = 0; k < K; ++k) {
            TORCH_CHECK(ps_p[k] >= 0 && ps_p[k] <= pe_p[k] && pe_p[k] <= P_all,
                        "slot_pt_starts/ends out of range");
            P_out += (pe_p[k] - ps_p[k]);
            out_pt_ptr_v[static_cast<size_t>(k + 1)] = P_out;
        }
    }

    const float* hx_p = hx_c.data_ptr<float>();
    const float* hy_p = hy_c.data_ptr<float>();
    const float* hh_p = hh_c.data_ptr<float>();
    const float* hvx_p = hvx_c.data_ptr<float>();
    const float* hvy_p = hvy_c.data_ptr<float>();
    const bool* hm_p = hm_c.data_ptr<bool>();
    const float* hw_p = hw_c.data_ptr<float>();
    const float* hl_p = hl_c.data_ptr<float>();
    const int32_t* ha_p = ha_c.data_ptr<int32_t>();

    auto fopt = torch::TensorOptions().dtype(torch::kFloat32);
    auto iopt = torch::TensorOptions().dtype(torch::kInt64);
    auto bopt = torch::TensorOptions().dtype(torch::kBool);

    // Pass 1: filter currently_valid at step (src_s + T_hist - 1), forcing ego true
    auto batch_ptr = torch::empty({K + 1}, iopt);
    auto av_indices = torch::empty({K}, iopt);
    auto center_pos = torch::empty({K, 2}, fopt);
    int64_t* bptr_p = batch_ptr.data_ptr<int64_t>();
    int64_t* av_p = av_indices.data_ptr<int64_t>();
    float* cp_p = center_pos.data_ptr<float>();

    const bool* last_valid_row = hm_p + (src_s + T_hist - 1) * N_all;
    std::vector<int64_t> kept_global;
    std::vector<int64_t> kept_local;
    kept_global.reserve(static_cast<size_t>(est_agents));
    kept_local.reserve(static_cast<size_t>(est_agents));
    bptr_p[0] = 0;
    for (int64_t k = 0; k < K; ++k) {
        const int64_t a0 = ag_s_p[k];
        const int64_t a1 = ag_e_p[k];
        const int64_t N = a1 - a0;
        const int64_t ego_loc = (N > 0 && ego_p[k] >= 0 && ego_p[k] < N) ? ego_p[k] : 0;
        int64_t ego_filtered = 0;
        for (int64_t i = 0; i < N; ++i) {
            const int64_t g = a0 + i;
            if (i == ego_loc || last_valid_row[g]) {
                if (i == ego_loc) ego_filtered = static_cast<int64_t>(kept_global.size()) - bptr_p[k];
                kept_global.push_back(g);
                kept_local.push_back(i);
            }
        }
        av_p[k] = ego_filtered;
        bptr_p[k + 1] = static_cast<int64_t>(kept_global.size());
    }

    const int64_t M_tot = bptr_p[K];
    auto valid_agent_map = torch::empty({M_tot}, iopt);
    auto agent_batch = torch::empty({M_tot}, iopt);
    auto position = torch::empty({M_tot, T, 2}, fopt);
    auto heading = torch::empty({M_tot, T}, fopt);
    auto velocity = torch::empty({M_tot, T, 2}, fopt);
    auto valid_mask = torch::zeros({M_tot, T}, bopt);
    auto agent_type = torch::empty({M_tot}, iopt);
    auto shape = torch::zeros({M_tot, T, 3}, fopt);
    auto category = torch::full({M_tot}, 3, iopt);
    auto agent_valid_mask = torch::zeros({M_tot, num_tokens}, bopt);
    auto token_pos = torch::empty({M_tot, num_tokens, 2}, fopt);
    auto token_heading = torch::empty({M_tot, num_tokens}, fopt);
    auto token_idx = torch::zeros({M_tot, num_tokens}, iopt);
    auto agent_center_pos = torch::empty({M_tot, 2}, fopt);
    auto c_pt_pos = do_map ? torch::empty({P_out, 3}, fopt) : torch::empty({0, 3}, fopt);
    auto c_pt_traj = do_map ? torch::empty({P_out, 3, 2}, fopt) : torch::empty({0, 3, 2}, fopt);

    if (M_tot == 0) {
        if (do_map && P_out > 0) {
            const float* mpp_p0 = mpp_c.data_ptr<float>();
            const float* mpt_p0 = mpt_c.data_ptr<float>();
            const int64_t* ps_p0 = pt_s_c.data_ptr<int64_t>();
            const int64_t* pe_p0 = pt_e_c.data_ptr<int64_t>();
            float* dpp_p0 = c_pt_pos.data_ptr<float>();
            float* dpt_p0 = c_pt_traj.data_ptr<float>();
            for (int64_t k = 0; k < K; ++k) {
                cp_p[k * 2 + 0] = 0.0f;
                cp_p[k * 2 + 1] = 0.0f;
                const int64_t s0 = ps_p0[k];
                const int64_t cnt = pe_p0[k] - s0;
                if (cnt > 0) {
                    const int64_t dst0 = out_pt_ptr_v[static_cast<size_t>(k)];
                    std::memcpy(dpp_p0 + dst0 * 3, mpp_p0 + s0 * 3, static_cast<size_t>(cnt * 3) * sizeof(float));
                    std::memcpy(dpt_p0 + dst0 * 6, mpt_p0 + s0 * 6, static_cast<size_t>(cnt * 6) * sizeof(float));
                }
            }
        } else {
            center_pos.zero_();
        }
        return {
            position, heading, velocity, valid_mask, agent_type, shape, category,
            agent_valid_mask, token_pos, token_heading, token_idx,
            agent_batch, batch_ptr, av_indices, center_pos, agent_center_pos, valid_agent_map,
            c_pt_pos, c_pt_traj
        };
    }

    int64_t* vam_p = valid_agent_map.data_ptr<int64_t>();
    int64_t* ab_p = agent_batch.data_ptr<int64_t>();
    float* pos_p = position.data_ptr<float>();
    float* head_p = heading.data_ptr<float>();
    float* vel_p = velocity.data_ptr<float>();
    bool* vm_p = valid_mask.data_ptr<bool>();
    int64_t* at_p = agent_type.data_ptr<int64_t>();
    float* shp_p = shape.data_ptr<float>();
    int64_t* cat_p = category.data_ptr<int64_t>();
    bool* avm_p = agent_valid_mask.data_ptr<bool>();
    float* tpos_p = token_pos.data_ptr<float>();
    float* thead_p = token_heading.data_ptr<float>();
    int64_t* tidx_p = token_idx.data_ptr<int64_t>();
    float* acp_p = agent_center_pos.data_ptr<float>();
    const float* mpp_p = do_map ? mpp_c.data_ptr<float>() : nullptr;
    const float* mpt_p = do_map ? mpt_c.data_ptr<float>() : nullptr;
    const int64_t* ps_p = do_map ? pt_s_c.data_ptr<int64_t>() : nullptr;
    const int64_t* pe_p = do_map ? pt_e_c.data_ptr<int64_t>() : nullptr;
    float* dpp_p = do_map ? c_pt_pos.data_ptr<float>() : nullptr;
    float* dpt_p = do_map ? c_pt_traj.data_ptr<float>() : nullptr;

    constexpr double kTwoPi = 2.0 * M_PI;
    constexpr float kHl = 2.4f;
    constexpr float kHw = 1.0f;
    const float max_err_f = static_cast<float>(max_quant_err);
    const int64_t n_threads = std::max<int64_t>(1, std::min<int64_t>(num_workers, std::max<int64_t>(1, K)));

    bbx_parallel_for_workers(K, n_threads, [&](int64_t k, int64_t) {
        const int64_t m0 = bptr_p[k];
        const int64_t m1 = bptr_p[k + 1];
        float cpx = 0.0f;
        float cpy = 0.0f;
        if (m0 >= m1) {
            cp_p[k * 2 + 0] = 0.0f;
            cp_p[k * 2 + 1] = 0.0f;
            if (do_map) {
                const int64_t s0 = ps_p[k];
                const int64_t cnt = pe_p[k] - s0;
                if (cnt > 0) {
                    const int64_t dst0 = out_pt_ptr_v[static_cast<size_t>(k)];
                    std::memcpy(dpp_p + dst0 * 3, mpp_p + s0 * 3, static_cast<size_t>(cnt * 3) * sizeof(float));
                    std::memcpy(dpt_p + dst0 * 6, mpt_p + s0 * 6, static_cast<size_t>(cnt * 6) * sizeof(float));
                }
            }
            return;
        }
        const int64_t ego_m = m0 + av_p[k];
        cat_p[ego_m] = 5;

        // Pass A: copy time-major history, back-fill, forward-fill, clean heading jumps
        for (int64_t m = m0; m < m1; ++m) {
            const int64_t g = kept_global[static_cast<size_t>(m)];
            vam_p[m] = kept_local[static_cast<size_t>(m)];
            ab_p[m] = k;

            int32_t raw_t = ha_p[g] - 1;
            if (raw_t < 0) raw_t = 0;
            else if (raw_t > 2) raw_t = 2;
            at_p[m] = static_cast<int64_t>(raw_t);

            const float w = hw_p[g];
            const float l = hl_p[g];
            float* sp = shp_p + m * T * 3;
            for (int64_t t = 0; t < T; ++t) {
                sp[t * 3 + 0] = w;
                sp[t * 3 + 1] = l;
            }

            float* mp = pos_p + m * T * 2;
            float* mh = head_p + m * T;
            float* mv = vel_p + m * T * 2;
            bool* mm = vm_p + m * T;

            int64_t first_v = -1;
            for (int64_t t = 0; t < T_hist; ++t) {
                const int64_t row = (src_s + t) * N_all + g;
                const bool v = hm_p[row];
                mm[t] = v;
                if (first_v < 0 && v) first_v = t;
            }
            if (first_v < 0) {
                for (int64_t t = 0; t < T_hist; ++t) {
                    const int64_t row = (src_s + t) * N_all + g;
                    mp[t * 2 + 0] = hx_p[row];
                    mp[t * 2 + 1] = hy_p[row];
                    mh[t] = hh_p[row];
                    mv[t * 2 + 0] = hvx_p[row];
                    mv[t * 2 + 1] = hvy_p[row];
                }
                std::memset(mp + T_hist * 2, 0, static_cast<size_t>(T_future * 2) * sizeof(float));
                std::memset(mh + T_hist, 0, static_cast<size_t>(T_future) * sizeof(float));
                std::memset(mv + T_hist * 2, 0, static_cast<size_t>(T_future * 2) * sizeof(float));
            } else {
                const int64_t frow = (src_s + first_v) * N_all + g;
                float lx = hx_p[frow], ly = hy_p[frow];
                float lh = hh_p[frow];
                float lvx = hvx_p[frow], lvy = hvy_p[frow];
                for (int64_t t = 0; t < first_v; ++t) {
                    mp[t * 2 + 0] = lx; mp[t * 2 + 1] = ly;
                    mh[t] = lh;
                    mv[t * 2 + 0] = lvx; mv[t * 2 + 1] = lvy;
                }
                for (int64_t t = first_v; t < T_hist; ++t) {
                    if (mm[t]) {
                        const int64_t row = (src_s + t) * N_all + g;
                        lx = hx_p[row]; ly = hy_p[row];
                        lh = hh_p[row];
                        lvx = hvx_p[row]; lvy = hvy_p[row];
                    }
                    mp[t * 2 + 0] = lx; mp[t * 2 + 1] = ly;
                    mh[t] = lh;
                    mv[t * 2 + 0] = lvx; mv[t * 2 + 1] = lvy;
                }
                for (int64_t t = T_hist; t < T; ++t) {
                    mp[t * 2 + 0] = lx; mp[t * 2 + 1] = ly;
                    mh[t] = lh;
                    mv[t * 2 + 0] = lvx; mv[t * 2 + 1] = lvy;
                }
                float prev_clean_h = mh[first_v];
                for (int64_t t = first_v + 1; t < T_hist; ++t) {
                    if (!mm[t]) continue;
                    const float cur_hv = mh[t];
                    double hdiff = std::fmod(std::fabs(static_cast<double>(cur_hv) - static_cast<double>(prev_clean_h)), kTwoPi);
                    const double alt = kTwoPi - hdiff;
                    if (alt < hdiff) hdiff = alt;
                    if (hdiff > 1.0) {
                        mh[t] = prev_clean_h;
                    } else {
                        prev_clean_h = cur_hv;
                    }
                }
            }
        }

        // Scene center: ego at T_hist - 1
        cpx = pos_p[(ego_m * T + (T_hist - 1)) * 2 + 0];
        cpy = pos_p[(ego_m * T + (T_hist - 1)) * 2 + 1];
        cp_p[k * 2 + 0] = cpx;
        cp_p[k * 2 + 1] = cpy;

        // Pass B: fused motion token matching + >max_quant_err fallback + centering
        for (int64_t m = m0; m < m1; ++m) {
            const int64_t g = kept_global[static_cast<size_t>(m)];
            acp_p[m * 2 + 0] = cpx;
            acp_p[m * 2 + 1] = cpy;
            float* mp = pos_p + m * T * 2;
            const float* mh = head_p + m * T;
            const bool* mm = vm_p + m * T;
            float* tp = tpos_p + m * num_tokens * 2;
            float* th = thead_p + m * num_tokens;
            bool* avm = avm_p + m * num_tokens;
            int64_t* ti_row = tidx_p + m * num_tokens;

            // Match historical tokens [0 .. num_ht) BEFORE centering mp
            if (num_ht > 0) {
                const int64_t ty = at_p[m];
                const MotionKdTree& tree = *trees[ty];
                float prev_px = mp[0];
                float prev_py = mp[1];
                float prev_h_v = mh[0];
                float last_cx = 0.0f, last_cy = 0.0f, last_cc = 0.0f, last_sc = 0.0f;
                bool last_vp = false;
                float last_mtpx = 0.0f, last_mtpy = 0.0f, last_mth = 0.0f;

                for (int64_t hti = 0; hti < num_ht; ++hti) {
                    const int64_t st = (hti + 1) * shift;
                    const float cx = mp[st * 2 + 0];
                    const float cy = mp[st * 2 + 1];
                    const float ch = mh[st];
                    const float cc = std::cos(ch);
                    const float sc = std::sin(ch);
                    const bool vp = mm[hti * shift];
                    const float cos_ph = std::cos(prev_h_v);
                    const float sin_ph = std::sin(prev_h_v);

                    float mtpx = 0.0f, mtpy = 0.0f, mth = 0.0f;
                    int64_t tok_k = 0;
                    if (hti > 0 && !last_vp &&
                        cx == last_cx && cy == last_cy &&
                        cc == last_cc && sc == last_sc) {
                        tok_k = ti_row[hti - 1];
                        mtpx = last_mtpx;
                        mtpy = last_mtpy;
                        mth = last_mth;
                        if (vp && tok_k >= 0 && tok_k < tree.K) {
                            const double px = static_cast<double>(prev_px);
                            const double py = static_cast<double>(prev_py);
                            const double ct = static_cast<double>(cos_ph);
                            const double st_d = static_cast<double>(sin_ph);
                            const double* ck = tree.cb_raw.data() + tok_k * 8;
                            const double mw_x0 = ck[0] * ct - ck[1] * st_d + px, mw_y0 = ck[0] * st_d + ck[1] * ct + py;
                            const double mw_x1 = ck[2] * ct - ck[3] * st_d + px, mw_y1 = ck[2] * st_d + ck[3] * ct + py;
                            const double mw_x2 = ck[4] * ct - ck[5] * st_d + px, mw_y2 = ck[4] * st_d + ck[5] * ct + py;
                            const double mw_x3 = ck[6] * ct - ck[7] * st_d + px, mw_y3 = ck[6] * st_d + ck[7] * ct + py;
                            prev_px = static_cast<float>(((mw_x0 + mw_x1) + (mw_x2 + mw_x3)) / 4.0);
                            prev_py = static_cast<float>(((mw_y0 + mw_y1) + (mw_y2 + mw_y3)) / 4.0);
                            prev_h_v = static_cast<float>(std::atan2(mw_y0 - mw_y3, mw_x0 - mw_x3));
                        }
                    } else {
                        const float hl_c = kHl * cc;
                        const float hl_s = kHl * sc;
                        const float hw_s = kHw * sc;
                        const float hw_c = kHw * cc;
                        const double px = static_cast<double>(prev_px);
                        const double py = static_cast<double>(prev_py);
                        const double ct = static_cast<double>(cos_ph);
                        const double st_d = static_cast<double>(sin_ph);

                        const double dx0 = static_cast<double>((cx + hl_c) - hw_s) - px;
                        const double dy0 = static_cast<double>((cy + hl_s) + hw_c) - py;
                        const double dx1 = static_cast<double>((cx + hl_c) + hw_s) - px;
                        const double dy1 = static_cast<double>((cy + hl_s) - hw_c) - py;
                        const double dx2 = static_cast<double>((cx - hl_c) + hw_s) - px;
                        const double dy2 = static_cast<double>((cy - hl_s) - hw_c) - py;
                        const double dx3 = static_cast<double>((cx - hl_c) - hw_s) - px;
                        const double dy3 = static_cast<double>((cy - hl_s) + hw_c) - py;

                        const double qx0 = dx0 * ct + dy0 * st_d, qy0 = -dx0 * st_d + dy0 * ct;
                        const double qx1 = dx1 * ct + dy1 * st_d, qy1 = -dx1 * st_d + dy1 * ct;
                        const double qx2 = dx2 * ct + dy2 * st_d, qy2 = -dx2 * st_d + dy2 * ct;
                        const double qx3 = dx3 * ct + dy3 * st_d, qy3 = -dx3 * st_d + dy3 * ct;

                        const int64_t seed_k = (hti > 0) ? ti_row[hti - 1] : -1;
                        tok_k = match_single_motion_query(qx0, qy0, qx1, qy1, qx2, qy2, qx3, qy3, tree, seed_k);

                        const double* ck = tree.cb_raw.data() + tok_k * 8;
                        const double mw_x0 = ck[0] * ct - ck[1] * st_d + px, mw_y0 = ck[0] * st_d + ck[1] * ct + py;
                        const double mw_x1 = ck[2] * ct - ck[3] * st_d + px, mw_y1 = ck[2] * st_d + ck[3] * ct + py;
                        const double mw_x2 = ck[4] * ct - ck[5] * st_d + px, mw_y2 = ck[4] * st_d + ck[5] * ct + py;
                        const double mw_x3 = ck[6] * ct - ck[7] * st_d + px, mw_y3 = ck[6] * st_d + ck[7] * ct + py;

                        const float f0x = static_cast<float>(mw_x0), f0y = static_cast<float>(mw_y0);
                        const float f1x = static_cast<float>(mw_x1), f1y = static_cast<float>(mw_y1);
                        const float f2x = static_cast<float>(mw_x2), f2y = static_cast<float>(mw_y2);
                        const float f3x = static_cast<float>(mw_x3), f3y = static_cast<float>(mw_y3);

                        mtpx = (((f0x + f1x) + f2x) + f3x) * 0.25f;
                        mtpy = (((f0y + f1y) + f2y) + f3y) * 0.25f;
                        mth = std::atan2(f0y - f3y, f0x - f3x);

                        if (vp) {
                            prev_px = static_cast<float>(((mw_x0 + mw_x1) + (mw_x2 + mw_x3)) / 4.0);
                            prev_py = static_cast<float>(((mw_y0 + mw_y1) + (mw_y2 + mw_y3)) / 4.0);
                            prev_h_v = static_cast<float>(std::atan2(mw_y0 - mw_y3, mw_x0 - mw_x3));
                        }
                    }

                    ti_row[hti] = tok_k;
                    last_cx = cx; last_cy = cy; last_cc = cc; last_sc = sc;
                    last_vp = vp; last_mtpx = mtpx; last_mtpy = mtpy; last_mth = mth;

                    // Exact >max_quant_err codebook fallback against raw pre-fill global history
                    const int64_t rrow = (src_s + st) * N_all + g;
                    const float rx = hx_p[rrow];
                    const float ry = hy_p[rrow];
                    const float dqx = rx - mtpx;
                    const float dqy = ry - mtpy;
                    if (std::sqrt(dqx * dqx + dqy * dqy) > max_err_f) {
                        tp[hti * 2 + 0] = rx - cpx;
                        tp[hti * 2 + 1] = ry - cpy;
                        th[hti] = hh_p[rrow];
                    } else {
                        tp[hti * 2 + 0] = mtpx - cpx;
                        tp[hti * 2 + 1] = mtpy - cpy;
                        th[hti] = mth;
                    }
                    avm[hti] = (mm[st] && mm[hti * shift]);
                }
            }

            // Center all T positions and populate future token_pos/token_heading/agent_valid_mask
            for (int64_t t = 0; t < T; ++t) {
                mp[t * 2 + 0] -= cpx;
                mp[t * 2 + 1] -= cpy;
            }
            for (int64_t ti = num_ht; ti < num_tokens; ++ti) {
                const int64_t st = (ti + 1) * shift;
                const int64_t st_prev = ti * shift;
                tp[ti * 2 + 0] = mp[st * 2 + 0];
                tp[ti * 2 + 1] = mp[st * 2 + 1];
                th[ti] = mh[st];
                avm[ti] = (mm[st] && mm[st_prev]);
            }
        }

        // Pass C: center map tokens for slot k straight into contiguous output slice
        if (do_map) {
            const int64_t s0 = ps_p[k];
            const int64_t s1 = pe_p[k];
            const int64_t dst0 = out_pt_ptr_v[static_cast<size_t>(k)];
            const int64_t cnt = s1 - s0;
            for (int64_t j = 0; j < cnt; ++j) {
                const int64_t sp = s0 + j;
                const int64_t dp = dst0 + j;
                dpp_p[dp * 3 + 0] = mpp_p[sp * 3 + 0] - cpx;
                dpp_p[dp * 3 + 1] = mpp_p[sp * 3 + 1] - cpy;
                dpp_p[dp * 3 + 2] = mpp_p[sp * 3 + 2];
                const float* s6 = mpt_p + sp * 6;
                float* d6 = dpt_p + dp * 6;
                d6[0] = s6[0] - cpx; d6[1] = s6[1] - cpy;
                d6[2] = s6[2] - cpx; d6[3] = s6[3] - cpy;
                d6[4] = s6[4] - cpx; d6[5] = s6[5] - cpy;
            }
        }
    });

    return {
        position, heading, velocity, valid_mask, agent_type, shape, category,
        agent_valid_mask, token_pos, token_heading, token_idx,
        agent_batch, batch_ptr, av_indices, center_pos, agent_center_pos, valid_agent_map,
        c_pt_pos, c_pt_traj
    };
}

// Parallel gather of immutable map token attributes from a pre-packed master wavefront slab
// for arbitrary surviving slot ranges (eliminates torch.cat + repeat_interleave on wavefront shrink).
std::vector<torch::Tensor> smart_gather_map_slab_cpu(
        torch::Tensor m_orient,
        torch::Tensor m_tok_idx,
        torch::Tensor m_type,
        torch::Tensor m_pl_type,
        torch::Tensor m_side,
        torch::Tensor m_valid,
        torch::Tensor m_pred,
        torch::Tensor m_target,
        torch::Tensor m_poly_idx,
        torch::Tensor slot_pt_starts,
        torch::Tensor slot_pt_ends,
        int64_t num_workers) {
    TORCH_CHECK(m_orient.device().is_cpu() && m_tok_idx.device().is_cpu() &&
                m_type.device().is_cpu() && m_pl_type.device().is_cpu() &&
                m_side.device().is_cpu() && m_valid.device().is_cpu() &&
                m_pred.device().is_cpu() && m_target.device().is_cpu() &&
                m_poly_idx.device().is_cpu() && slot_pt_starts.device().is_cpu() &&
                slot_pt_ends.device().is_cpu(),
                "smart_gather_map_slab_cpu expects CPU tensors");
    TORCH_CHECK(m_orient.dim() == 1, "smart_gather_map_slab_cpu master tensors must be 1D");
    const int64_t P_all = m_orient.size(0);
    TORCH_CHECK(m_tok_idx.dim() == 1 && m_tok_idx.size(0) == P_all &&
                m_type.dim() == 1 && m_type.size(0) == P_all &&
                m_pl_type.dim() == 1 && m_pl_type.size(0) == P_all &&
                m_side.dim() == 1 && m_side.size(0) == P_all &&
                m_valid.dim() == 1 && m_valid.size(0) == P_all &&
                m_pred.dim() == 1 && m_pred.size(0) == P_all &&
                m_target.dim() == 1 && m_target.size(0) == P_all &&
                m_poly_idx.dim() == 1 && m_poly_idx.size(0) == P_all,
                "smart_gather_map_slab_cpu master tensors must all be 1D with matching length");
    auto c_orient = m_orient.contiguous();
    auto c_tok_idx = m_tok_idx.contiguous();
    auto c_type = m_type.contiguous();
    auto c_pl_type = m_pl_type.contiguous();
    auto c_side = m_side.contiguous();
    auto c_valid = m_valid.contiguous();
    auto c_pred = m_pred.contiguous();
    auto c_target = m_target.contiguous();
    auto c_poly_idx = m_poly_idx.contiguous();
    auto ps_c = slot_pt_starts.to(torch::kInt64).contiguous();
    auto pe_c = slot_pt_ends.to(torch::kInt64).contiguous();
    TORCH_CHECK(ps_c.dim() == 1 && pe_c.dim() == 1 && ps_c.size(0) == pe_c.size(0),
                "slot_pt_starts/ends must be 1D with equal length");
    const int64_t K = ps_c.size(0);
    const int64_t* ps_p = ps_c.data_ptr<int64_t>();
    const int64_t* pe_p = pe_c.data_ptr<int64_t>();

    auto iopt = torch::TensorOptions().dtype(torch::kInt64);
    auto pt_counts = torch::empty({K}, iopt);
    auto pt_ptr = torch::empty({K + 1}, iopt);
    int64_t* cnt_p = pt_counts.data_ptr<int64_t>();
    int64_t* ptr_p = pt_ptr.data_ptr<int64_t>();
    ptr_p[0] = 0;
    for (int64_t k = 0; k < K; ++k) {
        TORCH_CHECK(ps_p[k] >= 0 && ps_p[k] <= pe_p[k] && pe_p[k] <= P_all,
                    "slot_pt_starts/ends out of bounds");
        const int64_t c = pe_p[k] - ps_p[k];
        cnt_p[k] = c;
        ptr_p[k + 1] = ptr_p[k] + c;
    }
    const int64_t P_out = ptr_p[K];

    auto o_orient = torch::empty({P_out}, c_orient.options());
    auto o_tok = torch::empty({P_out}, c_tok_idx.options());
    auto o_type = torch::empty({P_out}, c_type.options());
    auto o_pl_type = torch::empty({P_out}, c_pl_type.options());
    auto o_side = torch::empty({P_out}, c_side.options());
    auto o_valid = torch::empty({P_out}, c_valid.options());
    auto o_pred = torch::empty({P_out}, c_pred.options());
    auto o_target = torch::empty({P_out}, c_target.options());
    auto o_poly = torch::empty({P_out}, c_poly_idx.options());
    auto o_batch = torch::empty({P_out}, iopt);

    if (P_out == 0) {
        return {o_orient, o_tok, o_type, o_pl_type, o_side, o_valid, o_pred, o_target, o_poly, pt_counts, o_batch, pt_ptr};
    }

    auto copy_1d = [](const torch::Tensor& src, torch::Tensor& dst, int64_t s0, int64_t d0, int64_t cnt) {
        if (cnt <= 0) return;
        const size_t es = static_cast<size_t>(src.element_size());
        std::memcpy(
            static_cast<char*>(dst.data_ptr()) + static_cast<size_t>(d0) * es,
            static_cast<const char*>(src.data_ptr()) + static_cast<size_t>(s0) * es,
            static_cast<size_t>(cnt) * es);
    };
    int64_t* batch_p = o_batch.data_ptr<int64_t>();
    const int64_t n_threads = std::max<int64_t>(1, std::min<int64_t>(num_workers, K));
    bbx_parallel_for_workers(K, n_threads, [&](int64_t k, int64_t) {
        const int64_t s0 = ps_p[k];
        const int64_t d0 = ptr_p[k];
        const int64_t cnt = cnt_p[k];
        if (cnt <= 0) return;
        copy_1d(c_orient, o_orient, s0, d0, cnt);
        copy_1d(c_tok_idx, o_tok, s0, d0, cnt);
        copy_1d(c_type, o_type, s0, d0, cnt);
        copy_1d(c_pl_type, o_pl_type, s0, d0, cnt);
        copy_1d(c_side, o_side, s0, d0, cnt);
        copy_1d(c_valid, o_valid, s0, d0, cnt);
        copy_1d(c_pred, o_pred, s0, d0, cnt);
        copy_1d(c_target, o_target, s0, d0, cnt);
        copy_1d(c_poly_idx, o_poly, s0, d0, cnt);
        for (int64_t j = 0; j < cnt; ++j) batch_p[d0 + j] = k;
    });

    return {o_orient, o_tok, o_type, o_pl_type, o_side, o_valid, o_pred, o_target, o_poly, pt_counts, o_batch, pt_ptr};
}

// Multi-threaded open-loop trajectory scatter (pred_traj/pred_head -> sim_x/y/h at rollout_idx)
// with fused un-centering and tail-hold (eliminates single-threaded NumPy fancy indexing).
void wosac_open_loop_scatter_mt_cpu(
        torch::Tensor pred_traj,          // (M_ds, P, 2) float32
        torch::Tensor pred_head,          // (M_ds, P) float32
        torch::Tensor matched_env,        // (K,) int64
        torch::Tensor matched_ds,         // (K,) int64
        torch::Tensor matched_cx,         // (K,) float32
        torch::Tensor matched_cy,         // (K,) float32
        torch::Tensor sim_x,              // (N, R, T) float32 in/out
        torch::Tensor sim_y,              // (N, R, T) float32 in/out
        torch::Tensor sim_h,              // (N, R, T) float32 in/out
        int64_t rollout_idx,
        int64_t num_hist,
        int64_t pred_steps,
        int64_t ds_offset,
        int64_t num_workers) {
    TORCH_CHECK(sim_x.device().is_cpu() && sim_y.device().is_cpu() && sim_h.device().is_cpu() &&
                pred_traj.device().is_cpu() && pred_head.device().is_cpu() &&
                matched_env.device().is_cpu() && matched_ds.device().is_cpu() &&
                matched_cx.device().is_cpu() && matched_cy.device().is_cpu(),
                "wosac_open_loop_scatter_mt_cpu expects CPU tensors");
    TORCH_CHECK(sim_x.is_contiguous() && sim_y.is_contiguous() && sim_h.is_contiguous() &&
                sim_x.scalar_type() == torch::kFloat32 && sim_y.scalar_type() == torch::kFloat32 &&
                sim_h.scalar_type() == torch::kFloat32 && sim_x.dim() == 3 &&
                sim_y.sizes() == sim_x.sizes() && sim_h.sizes() == sim_x.sizes(),
                "sim_x/y/h must be contiguous float32 (N, R, T)");
    TORCH_CHECK(num_hist >= 0 && pred_steps >= 0,
                "wosac_open_loop_scatter_mt_cpu expects non-negative num_hist and pred_steps");
    auto pt_c = pred_traj.to(torch::kFloat32).contiguous();
    auto ph_c = pred_head.to(torch::kFloat32).contiguous();
    auto me_c = matched_env.to(torch::kInt64).contiguous();
    auto md_c = matched_ds.to(torch::kInt64).contiguous();
    auto cx_c = matched_cx.to(torch::kFloat32).contiguous();
    auto cy_c = matched_cy.to(torch::kFloat32).contiguous();
    TORCH_CHECK(pt_c.dim() == 3 && pt_c.size(2) == 2 &&
                ph_c.dim() == 2 && ph_c.size(0) == pt_c.size(0) && ph_c.size(1) == pt_c.size(1),
                "pred_traj must be (M, P, 2) and pred_head must be (M, P)");
    TORCH_CHECK(me_c.dim() == 1 && md_c.dim() == 1 && cx_c.dim() == 1 && cy_c.dim() == 1 &&
                md_c.size(0) == me_c.size(0) && cx_c.size(0) == me_c.size(0) && cy_c.size(0) == me_c.size(0),
                "matched_{env,ds,cx,cy} must be 1D tensors of equal length");

    const int64_t N = sim_x.size(0);
    const int64_t R = sim_x.size(1);
    const int64_t T = sim_x.size(2);
    const int64_t K = me_c.size(0);
    TORCH_CHECK(rollout_idx >= 0 && rollout_idx < R, "rollout_idx out of bounds");
    if (K == 0 || num_hist >= T) return;
    const int64_t P_src = pt_c.size(1);
    const int64_t ps = std::min<int64_t>(pred_steps, std::min<int64_t>(P_src, T - num_hist));
    const int64_t M_ds = pt_c.size(0);

    const float* pt_p = pt_c.data_ptr<float>();
    const float* ph_p = ph_c.data_ptr<float>();
    const int64_t* me_p = me_c.data_ptr<int64_t>();
    const int64_t* md_p = md_c.data_ptr<int64_t>();
    const float* cx_p = cx_c.data_ptr<float>();
    const float* cy_p = cy_c.data_ptr<float>();
    float* sx_p = sim_x.data_ptr<float>();
    float* sy_p = sim_y.data_ptr<float>();
    float* sh_p = sim_h.data_ptr<float>();
    const int64_t RT = R * T;
    const int64_t r_off = rollout_idx * T;

    bbx_parallel_for_chunks(K, num_workers, 64, [&](int64_t k0, int64_t k1, int64_t) {
        for (int64_t k = k0; k < k1; ++k) {
            const int64_t ei = me_p[k];
            const int64_t di = md_p[k] - ds_offset;
            if (ei < 0 || ei >= N || di < 0 || di >= M_ds) continue;
            const int64_t dst_base = ei * RT + r_off + num_hist;
            float* dx = sx_p + dst_base;
            float* dy = sy_p + dst_base;
            float* dh = sh_p + dst_base;
            if (ps > 0) {
                const float cx = cx_p[k];
                const float cy = cy_p[k];
                const float* src_xy = pt_p + di * P_src * 2;
                const float* src_h = ph_p + di * P_src;
                for (int64_t t = 0; t < ps; ++t) {
                    dx[t] = src_xy[t * 2 + 0] + cx;
                    dy[t] = src_xy[t * 2 + 1] + cy;
                    dh[t] = src_h[t];
                }
                const int64_t rem = (T - num_hist) - ps;
                if (rem > 0) {
                    const float lx = dx[ps - 1];
                    const float ly = dy[ps - 1];
                    const float lh = dh[ps - 1];
                    for (int64_t t = 0; t < rem; ++t) {
                        dx[ps + t] = lx;
                        dy[ps + t] = ly;
                        dh[ps + t] = lh;
                    }
                }
            } else {
                const int64_t rem = T - num_hist;
                std::memset(dx, 0, static_cast<size_t>(rem) * sizeof(float));
                std::memset(dy, 0, static_cast<size_t>(rem) * sizeof(float));
                std::memset(dh, 0, static_cast<size_t>(rem) * sizeof(float));
            }
        }
    });
}

// Multi-threaded initialization of open-loop sim_{x,y,z,h} (N, R, T):
// copies observed prefix [:hist_fill] from gt[:, 0, :hist_fill], zeros sim_z[:, :, hist_fill:],
// and fills unmatched agent hold positions [num_hist:] from gt[:, 0, num_hist - 1].
void wosac_open_loop_init_hist_mt_cpu(
        torch::Tensor gt_x,
        torch::Tensor gt_y,
        torch::Tensor gt_z,
        torch::Tensor gt_h,
        torch::Tensor sim_x,
        torch::Tensor sim_y,
        torch::Tensor sim_z,
        torch::Tensor sim_h,
        torch::Tensor unmatched_mask,   // (N,) bool
        int64_t num_hist,
        int64_t num_workers) {
    TORCH_CHECK(sim_x.device().is_cpu() && sim_y.device().is_cpu() &&
                sim_z.device().is_cpu() && sim_h.device().is_cpu() &&
                gt_x.device().is_cpu() && gt_y.device().is_cpu() &&
                gt_z.device().is_cpu() && gt_h.device().is_cpu() &&
                unmatched_mask.device().is_cpu(),
                "wosac_open_loop_init_hist_mt_cpu expects CPU tensors");
    TORCH_CHECK(sim_x.is_contiguous() && sim_y.is_contiguous() && sim_z.is_contiguous() && sim_h.is_contiguous() &&
                sim_x.scalar_type() == torch::kFloat32 && sim_y.scalar_type() == torch::kFloat32 &&
                sim_z.scalar_type() == torch::kFloat32 && sim_h.scalar_type() == torch::kFloat32 &&
                sim_x.dim() == 3 && sim_y.sizes() == sim_x.sizes() &&
                sim_z.sizes() == sim_x.sizes() && sim_h.sizes() == sim_x.sizes(),
                "sim_{x,y,z,h} must be contiguous float32 (N, R, T)");
    TORCH_CHECK(num_hist >= 0, "wosac_open_loop_init_hist_mt_cpu expects non-negative num_hist");
    auto gx_c = gt_x.to(torch::kFloat32).contiguous();
    auto gy_c = gt_y.to(torch::kFloat32).contiguous();
    auto gz_c = gt_z.to(torch::kFloat32).contiguous();
    auto gh_c = gt_h.to(torch::kFloat32).contiguous();
    auto um_c = unmatched_mask.to(torch::kBool).contiguous();
    const int64_t N = sim_x.size(0);
    const int64_t R = sim_x.size(1);
    const int64_t T = sim_x.size(2);
    TORCH_CHECK(gx_c.dim() == 3 && gx_c.size(0) == N && gy_c.sizes() == gx_c.sizes() &&
                gz_c.sizes() == gx_c.sizes() && gh_c.sizes() == gx_c.sizes(),
                "gt_{x,y,z,h} shape mismatch");
    TORCH_CHECK(um_c.dim() == 1 && um_c.size(0) == N, "unmatched_mask must have shape (N,)");
    if (N == 0 || R == 0 || T == 0) return;
    TORCH_CHECK(gx_c.size(1) >= 1, "gt_{x,y,z,h} must have at least 1 rollout dimension");

    const int64_t T_gt = gx_c.size(2);
    const int64_t R_gt = gx_c.size(1);
    const int64_t gt_stride = R_gt * T_gt;
    const int64_t hist_fill = std::min<int64_t>(num_hist, std::min<int64_t>(T, T_gt));
    const int64_t z_rem = T - hist_fill;
    const bool do_hold = (num_hist > 0 && num_hist < T && num_hist <= T_gt);
    const int64_t hold_rem = do_hold ? (T - num_hist) : 0;

    const float* gx_p = gx_c.data_ptr<float>();
    const float* gy_p = gy_c.data_ptr<float>();
    const float* gz_p = gz_c.data_ptr<float>();
    const float* gh_p = gh_c.data_ptr<float>();
    const bool* um_p = um_c.data_ptr<bool>();
    float* sx_p = sim_x.data_ptr<float>();
    float* sy_p = sim_y.data_ptr<float>();
    float* sz_p = sim_z.data_ptr<float>();
    float* sh_p = sim_h.data_ptr<float>();
    const int64_t RT = R * T;

    bbx_parallel_for_chunks(N, num_workers, 32, [&](int64_t n0, int64_t n1, int64_t) {
        for (int64_t n = n0; n < n1; ++n) {
            const float* src_x = gx_p + n * gt_stride;
            const float* src_y = gy_p + n * gt_stride;
            const float* src_z = gz_p + n * gt_stride;
            const float* src_h = gh_p + n * gt_stride;
            const bool is_unmatched = do_hold && um_p[n];
            const float hx = is_unmatched ? src_x[num_hist - 1] : 0.0f;
            const float hy = is_unmatched ? src_y[num_hist - 1] : 0.0f;
            const float hh = is_unmatched ? src_h[num_hist - 1] : 0.0f;
            const int64_t n_base = n * RT;
            for (int64_t r = 0; r < R; ++r) {
                const int64_t off = n_base + r * T;
                if (hist_fill > 0) {
                    const size_t hb = static_cast<size_t>(hist_fill) * sizeof(float);
                    std::memcpy(sx_p + off, src_x, hb);
                    std::memcpy(sy_p + off, src_y, hb);
                    std::memcpy(sz_p + off, src_z, hb);
                    std::memcpy(sh_p + off, src_h, hb);
                }
                if (z_rem > 0) {
                    std::memset(sz_p + off + hist_fill, 0, static_cast<size_t>(z_rem) * sizeof(float));
                }
                if (is_unmatched) {
                    float* dx = sx_p + off + num_hist;
                    float* dy = sy_p + off + num_hist;
                    float* dh = sh_p + off + num_hist;
                    for (int64_t t = 0; t < hold_rem; ++t) {
                        dx[t] = hx;
                        dy[t] = hy;
                        dh[t] = hh;
                    }
                }
            }
        }
    });
}

// Parallel deep-clone of a 3-slab collated Batch + C++ view reconstruction in one call.
std::vector<torch::Tensor> clone_batch_3slab_cpu(
        torch::Tensor slab0,
        torch::Tensor slab1,
        torch::Tensor slab2,
        const std::vector<int64_t>& view_slab_ids,
        const std::vector<int64_t>& view_offsets,
        const std::vector<int64_t>& view_numels,
        const std::vector<int64_t>& view_shapes_flat,
        const std::vector<int64_t>& view_shape_lens,
        int64_t num_workers) {
    TORCH_CHECK(slab0.device().is_cpu() && slab1.device().is_cpu() && slab2.device().is_cpu() &&
                slab0.is_contiguous() && slab1.is_contiguous() && slab2.is_contiguous() &&
                slab0.dim() == 1 && slab1.dim() == 1 && slab2.dim() == 1 &&
                slab0.storage_offset() == 0 && slab1.storage_offset() == 0 && slab2.storage_offset() == 0 &&
                !slab0.requires_grad() && !slab1.requires_grad() && !slab2.requires_grad(),
                "clone_batch_3slab_cpu expects contiguous 1D CPU slabs without grad or offset");
    const size_t V = view_slab_ids.size();
    TORCH_CHECK(view_offsets.size() == V && view_numels.size() == V && view_shape_lens.size() == V,
                "clone_batch_3slab_cpu view metadata length mismatch");

    torch::Tensor src_slabs[3] = {slab0, slab1, slab2};
    torch::Tensor dst_slabs[3] = {
        torch::empty_like(slab0),
        torch::empty_like(slab1),
        torch::empty_like(slab2),
    };

    struct CopyChunk {
        const uint8_t* src;
        uint8_t* dst;
        size_t nbytes;
    };
    constexpr size_t kChunkBytes = 256u * 1024u;
    std::vector<CopyChunk> chunks;
    size_t total_bytes = 0;
    for (int s = 0; s < 3; ++s) {
        const size_t nb = static_cast<size_t>(src_slabs[s].numel()) * static_cast<size_t>(src_slabs[s].element_size());
        if (nb == 0) continue;
        total_bytes += nb;
        const uint8_t* sp = reinterpret_cast<const uint8_t*>(src_slabs[s].data_ptr());
        uint8_t* dp = reinterpret_cast<uint8_t*>(dst_slabs[s].data_ptr());
        for (size_t off = 0; off < nb; off += kChunkBytes) {
            chunks.push_back({sp + off, dp + off, std::min(kChunkBytes, nb - off)});
        }
    }
    if (!chunks.empty()) {
        const int64_t eff_w = (total_bytes >= 512u * 1024u)
            ? std::max<int64_t>(1, std::min<int64_t>(num_workers, 16))
            : 1;
        bbx_parallel_for_workers(static_cast<int64_t>(chunks.size()), eff_w, [&](int64_t i, int64_t) {
            const CopyChunk& c = chunks[static_cast<size_t>(i)];
            std::memcpy(c.dst, c.src, c.nbytes);
        });
    }

    std::vector<torch::Tensor> out;
    out.reserve(3 + V);
    out.push_back(dst_slabs[0]);
    out.push_back(dst_slabs[1]);
    out.push_back(dst_slabs[2]);
    size_t shape_pos = 0;
    for (size_t i = 0; i < V; ++i) {
        const int64_t sid = view_slab_ids[i];
        TORCH_CHECK(sid >= 0 && sid < 3, "invalid slab id in clone_batch_3slab_cpu");
        const int64_t slen = view_shape_lens[i];
        TORCH_CHECK(slen >= 0 && shape_pos + static_cast<size_t>(slen) <= view_shapes_flat.size(),
                    "view_shapes_flat truncated or negative length");
        const int64_t v_off = view_offsets[i];
        const int64_t v_num = view_numels[i];
        const int64_t s_num = dst_slabs[sid].numel();
        TORCH_CHECK(v_off >= 0 && v_num >= 0 && v_off <= s_num && v_num <= s_num - v_off,
                    "view offset/numel out of slab bounds in clone_batch_3slab_cpu");
        c10::IntArrayRef shape_ref(view_shapes_flat.data() + shape_pos, static_cast<size_t>(slen));
        shape_pos += static_cast<size_t>(slen);
        out.push_back(dst_slabs[sid].narrow(0, v_off, v_num).view(shape_ref));
    }
    return out;
}

void wosac_zero_f32_mt_cpu(torch::Tensor arr, int64_t num_workers) {
    TORCH_CHECK(arr.device().is_cpu() && arr.is_contiguous() && arr.scalar_type() == torch::kFloat32,
                "wosac_zero_f32_mt_cpu expects contiguous CPU float32 tensor");
    const int64_t n = arr.numel();
    if (n <= 0) return;
    float* p = arr.data_ptr<float>();
    bbx_parallel_for_chunks(n, num_workers, 65536, [&](int64_t i0, int64_t i1, int64_t) {
        std::memset(p + i0, 0, static_cast<size_t>(i1 - i0) * sizeof(float));
    });
}

TORCH_LIBRARY(pufferlib, m) {
   m.def("compute_puff_advantage(Tensor(a!) values, Tensor(b!) rewards, Tensor(c!) terminations, Tensor(d!) truncations, Tensor(e!) importance, Tensor(f!) advantages, float gamma, float lambda, float rho_clip, float c_clip) -> ()");
   m.def("interpolate_polylines_batch(Tensor px_cat, Tensor py_cat, Tensor offsets, float distance, float split_distance) -> (Tensor, Tensor)");
   m.def("match_map_tokens_cpu(Tensor traj_flat_f64, Tensor sample_flat_f64, Tensor sample_sq_f64) -> Tensor");
   m.def("prepare_map_codebook_cpu(Tensor sample_flat_f64, Tensor sample_sq_f64) -> int");
   m.def("match_map_tokens_local_cpu(Tensor chunks_f32, Tensor cos_f32, Tensor sin_f32, Tensor sample_flat_f64, Tensor sample_sq_f64, int cb_handle) -> Tensor");
   m.def("interp_roads_prepacked_pt0_cpu(Tensor px_cat, Tensor py_cat, Tensor offsets, Tensor road_types, Tensor pl_types, Tensor center_pos, float distance, float split_distance) -> Tensor[]");
   m.def("finalize_agent_metadata_cpu(Tensor(a!) positions, Tensor valid_masks, Tensor center_pos, int sdc_index, int num_historical_steps, int shift, int max_pred_agents) -> (Tensor, Tensor)");
   m.def("fourier_embed_eval_cpu(Tensor c_in, Tensor freq_2pi, Tensor w0, Tensor b0, Tensor ln_w, Tensor ln_b, float ln_eps, Tensor w1, Tensor b1_sum, Tensor out_ln_w, Tensor out_ln_b, float out_ln_eps, Tensor out_w, Tensor out_b) -> Tensor");
   m.def("radius_2d_cpu(Tensor x, Tensor y, Tensor ptr_x, Tensor ptr_y, float r, int max_num_neighbors, bool exclude_self, bool swap_out) -> Tensor");
   m.def("smart_edge_attn_cpu(Tensor q, Tensor k, Tensor v, Tensor? r, Tensor? pr_w, Tensor? pr_b, float pr_eps, Tensor? w_krvr_t, Tensor? b_krvr, Tensor edge_index, int num_heads, int head_dim, float scale) -> Tensor");
   m.def("match_tokens_step_cpu(Tensor cur_local, Tensor cb, Tensor cb_sum) -> Tensor");
   m.def("prepare_motion_codebook_cpu(Tensor cb, Tensor cb_sum) -> int");
   m.def("match_tokens_step_update_cpu(Tensor cc_x, Tensor cc_y, Tensor(a!) prev_pos, Tensor(b!) prev_heading, Tensor cos_f32, Tensor sin_f32, Tensor valid_prev, Tensor cb, Tensor cb_sum, Tensor(c!) token_indices, Tensor(d!) token_contours, int step_idx, int cb_handle) -> ()");
   m.def("match_tokens_multi_type_step_update_cpu(Tensor cur_x, Tensor cur_y, Tensor cos_cur, Tensor sin_cur, Tensor(a!) prev_pos, Tensor(b!) prev_heading, Tensor cos_f32, Tensor sin_f32, Tensor valid_prev, Tensor agent_types, int handle_veh, int handle_ped, int handle_cyc, Tensor(c!) token_indices, Tensor(d!) token_pos, Tensor(e!) token_heading, int step_idx) -> ()");
   m.def("center_positions_inplace_cpu(Tensor(a!) positions, Tensor center_pos) -> ()");
   m.def("clean_agent_trajectories_cpu(Tensor(a!) positions, Tensor(b!) headings, Tensor(c!) velocities, Tensor valid_masks, Tensor center_pos) -> ()");
   m.def("read_binary_scenario_tensors_cpu(str filepath, int T) -> Tensor[]", &read_binary_scenario_tensors_cpu);
   m.def("signed_distance_to_segments_cpu(Tensor xys, Tensor xy_starts, Tensor start_to_end, Tensor dot_se_se, Tensor prior_idx, Tensor next_idx, Tensor is_prior_valid, Tensor is_next_valid, Tensor is_convex_before, Tensor is_convex_after) -> Tensor");
   m.def("prepare_road_edge_bvh_cpu(Tensor xy_starts, Tensor start_to_end, Tensor dot_se_se, Tensor prior_idx, Tensor next_idx, Tensor is_prior_valid, Tensor is_next_valid, Tensor is_convex_before, Tensor is_convex_after) -> int");
   m.def("prepare_road_edge_bvh_from_polylines_cpu(Tensor polyline_x, Tensor polyline_y, Tensor polyline_lengths, float cycle_tolerance) -> int");
   m.def("wosac_distance_to_road_edge_cpu(Tensor center_x, Tensor center_y, Tensor length, Tensor width, Tensor heading, Tensor valid, Tensor xy_starts, Tensor start_to_end, Tensor dot_se_se, Tensor prior_idx, Tensor next_idx, Tensor is_prior_valid, Tensor is_next_valid, Tensor is_convex_before, Tensor is_convex_after, int bvh_handle) -> Tensor");
   m.def("wosac_distance_to_road_edge_bvh_cpu(Tensor center_x, Tensor center_y, Tensor length, Tensor width, Tensor heading, Tensor valid, Tensor polyline_x, Tensor polyline_y, Tensor polyline_lengths, float cycle_tolerance, int bvh_handle) -> Tensor");
   m.def("wosac_distance_to_nearest_object_cpu(Tensor center_x, Tensor center_y, Tensor length, Tensor width, Tensor heading, Tensor valid, Tensor eval_indices, float corner_rounding_factor) -> Tensor");
   m.def("wosac_time_to_collision_cpu(Tensor center_x, Tensor center_y, Tensor length, Tensor width, Tensor heading, Tensor valid, Tensor eval_indices, float seconds_per_step) -> Tensor");
   m.def("wosac_histogram_ll_timeseries_cpu(Tensor log_values, Tensor sim_values, float min_val, float max_val, int num_bins, float additive_smoothing, bool treat_timesteps_independently) -> Tensor");
   m.def("wosac_kinematic_features_cpu(Tensor x, Tensor y, Tensor heading, float seconds_per_step) -> (Tensor, Tensor, Tensor, Tensor)");
   m.def("wosac_check_identical_rollouts_cpu(Tensor sim_x, Tensor sim_y, Tensor sim_heading, int num_workers) -> bool");
   m.def("wosac_apply_sim_valid_mask_cpu(Tensor(a!) gt_valid, Tensor sim_valid, int num_workers) -> int");
   m.def("wosac_kinematic_features_mt_cpu(Tensor x, Tensor y, Tensor heading, Tensor eval_indices, int R_use, float seconds_per_step, int num_workers) -> (Tensor, Tensor, Tensor, Tensor)");
   m.def("wosac_interaction_batch_cpu(Tensor center_x, Tensor center_y, Tensor heading, Tensor valid, Tensor length, Tensor width, Tensor agent_order, Tensor scen_ag_starts, Tensor scen_ag_ends, Tensor eval_to_result, Tensor ref_valid, int E, int R_use, float corner_rounding_factor, float seconds_per_step, int num_workers) -> (Tensor, Tensor, Tensor)");
   m.def("wosac_map_batch_cpu(Tensor sim_x, Tensor sim_y, Tensor sim_heading, Tensor ref_x, Tensor ref_y, Tensor ref_heading, Tensor ref_valid, Tensor length, Tensor width, Tensor eval_indices, Tensor eval_scen_order, Tensor scen_ev_starts, Tensor scen_ev_ends, Tensor poly_x, Tensor poly_y, Tensor poly_lengths, Tensor poly_pt_offsets, Tensor poly_order, Tensor scen_pl_starts, Tensor scen_pl_ends, int R_sim_use, float cycle_tolerance, float offroad_threshold, int num_workers) -> (Tensor, Tensor, Tensor, Tensor)");
   m.def("wosac_displacement_error_mt_cpu(Tensor sim_x, Tensor sim_y, Tensor ref_x, Tensor ref_y, Tensor ref_valid, Tensor eval_indices, int R_use, int num_workers) -> (Tensor, Tensor)");
   m.def("wosac_histogram_ll_timeseries_mt_cpu(Tensor log_values, Tensor sim_values, int R_effective, float min_val, float max_val, int num_bins, float additive_smoothing, bool treat_timesteps_independently, int num_workers) -> Tensor");
   m.def("wosac_histogram_ll_reduce_mt_cpu(Tensor log_values, Tensor sim_values, Tensor valid_mask, int R_effective, float min_val, float max_val, int num_bins, float additive_smoothing, bool treat_timesteps_independently, int num_workers) -> Tensor");
   m.def("smart_load_closed_loop_maps_stage1_cpu(str[] filepaths, int T_hist, int num_workers) -> Tensor[]", &smart_load_closed_loop_maps_stage1_cpu);
   m.def("smart_build_closed_loop_stage1_cpu(Tensor hist_pos, Tensor hist_head, Tensor hist_vel, Tensor hist_valid, Tensor hist_width, Tensor hist_length, Tensor hist_atype, Tensor map_agent_offsets, Tensor ego_local_indices, int T_hist, int T_future, int shift, int num_workers) -> Tensor[]");
   m.def("smart_build_closed_loop_finalize_cpu(Tensor(a!) token_pos, Tensor(b!) token_heading, Tensor matched_global_pos, Tensor matched_global_head, Tensor raw_hist_pos, Tensor raw_hist_head, Tensor agent_center_pos, float max_quant_err, int num_workers) -> ()");
   m.def("smart_center_map_batch_cpu(Tensor src_pt_pos, Tensor src_pt_traj_pos, Tensor pt_ptr, Tensor center_pos, int num_workers) -> (Tensor, Tensor)");
   m.def("smart_build_closed_loop_fused_cpu(Tensor hist_x, Tensor hist_y, Tensor hist_h, Tensor hist_vx, Tensor hist_vy, Tensor hist_valid, Tensor hist_width, Tensor hist_length, Tensor hist_atype, Tensor slot_ag_starts, Tensor slot_ag_ends, Tensor ego_local_indices, int src_s, int T_hist, int T_future, int shift, int handle_veh, int handle_ped, int handle_cyc, float max_quant_err, Tensor master_pt_pos, Tensor master_pt_traj, Tensor slot_pt_starts, Tensor slot_pt_ends, int num_workers) -> Tensor[]");
   m.def("smart_gather_map_slab_cpu(Tensor m_orient, Tensor m_tok_idx, Tensor m_type, Tensor m_pl_type, Tensor m_side, Tensor m_valid, Tensor m_pred, Tensor m_target, Tensor m_poly_idx, Tensor slot_pt_starts, Tensor slot_pt_ends, int num_workers) -> Tensor[]");
   m.def("wosac_open_loop_scatter_mt_cpu(Tensor pred_traj, Tensor pred_head, Tensor matched_env, Tensor matched_ds, Tensor matched_cx, Tensor matched_cy, Tensor(a!) sim_x, Tensor(b!) sim_y, Tensor(c!) sim_h, int rollout_idx, int num_hist, int pred_steps, int ds_offset, int num_workers) -> ()");
   m.def("wosac_open_loop_init_hist_mt_cpu(Tensor gt_x, Tensor gt_y, Tensor gt_z, Tensor gt_h, Tensor(a!) sim_x, Tensor(b!) sim_y, Tensor(c!) sim_z, Tensor(d!) sim_h, Tensor unmatched_mask, int num_hist, int num_workers) -> ()");
   m.def("clone_batch_3slab_cpu(Tensor slab0, Tensor slab1, Tensor slab2, int[] view_slab_ids, int[] view_offsets, int[] view_numels, int[] view_shapes_flat, int[] view_shape_lens, int num_workers) -> Tensor[]");
   m.def("wosac_zero_f32_mt_cpu(Tensor(a!) arr, int num_workers) -> ()");
   m.def("radius_2d_cuda(Tensor x, Tensor y, Tensor ptr_x, Tensor ptr_y, float r, int max_num_neighbors, bool exclude_self, bool swap_out) -> Tensor");
   m.def("radius_2d_csr_rel_feat_cuda(Tensor pos_src, Tensor head_src, Tensor pos_dst, Tensor head_dst, Tensor head_vec_dst, Tensor ptr_src, Tensor ptr_dst, float r, int max_num_neighbors, bool exclude_self) -> (Tensor, Tensor, Tensor)");
   m.def("temporal_csr_rel_feat_cuda(Tensor mask_win, Tensor pos_a, Tensor head_a, Tensor head_vec_q, int r_start, int q) -> (Tensor, Tensor, Tensor)");
   m.def("smart_step_edges_cuda(Tensor mask_win, Tensor pos_a, Tensor head_a, Tensor pos_q, Tensor head_q, Tensor head_vec_q, Tensor pos_pl, Tensor orient_pl, Tensor ptr_agent, Tensor ptr_pl, int r_start, int q, float a2a_radius, int a2a_max_neighbors, float pl2a_radius, int pl2a_max_neighbors) -> Tensor[]");
   m.def("smart_t0_edges_cuda(Tensor mask_h, Tensor pos_h, Tensor head_h, Tensor head_vec_h, Tensor pos_pl, Tensor orient_pl, Tensor ptr_agent, Tensor ptr_pl, int t_window, float a2a_radius, int a2a_max_neighbors, float pl2a_radius, int pl2a_max_neighbors) -> Tensor[]");
   m.def("fourier_embed_eval_cuda(Tensor c_in, Tensor freq_2pi, Tensor w0, Tensor b0, Tensor ln_w, Tensor ln_b, float ln_eps, Tensor w1, Tensor b1_sum, Tensor out_ln_w, Tensor out_ln_b, float out_ln_eps, Tensor out_w, Tensor out_b) -> Tensor");
   m.def("build_csr_cuda(Tensor edge_index, int num_dst) -> (Tensor, Tensor, Tensor)");
   m.def("smart_attn_layer_eval(Tensor x_dst, Tensor? x_src, Tensor? kv_pre, Tensor? r_sorted, Tensor dst_ptr, Tensor src_sorted, Tensor[] weights, int num_heads, int head_dim, float scale, bool is_self_attn, bool has_pos_emb, bool return_kv) -> (Tensor, Tensor)");
   m.def("smart_decoder_step_eval(Tensor h_q, Tensor[] kv_t_caches, Tensor[] pt2a_kv_caches, int r_start, int q, bool write_cache, Tensor r_t_sorted, Tensor dst_ptr_t, Tensor src_sorted_t, Tensor r_pl2a_sorted, Tensor dst_ptr_pl2a, Tensor src_sorted_pl2a, Tensor r_a2a_sorted, Tensor dst_ptr_a2a, Tensor src_sorted_a2a, Tensor[] all_weights, int num_layers, int num_heads, int head_dim, float scale) -> Tensor");
   m.def("smart_decoder_full_eval(Tensor feat_a, Tensor[] pt2a_kv_caches, Tensor[] kv_t_caches, Tensor r_t_sorted, Tensor dst_ptr_t, Tensor src_sorted_t, Tensor r_pl2a_sorted, Tensor dst_ptr_pl2a, Tensor src_sorted_pl2a, Tensor r_a2a_sorted, Tensor dst_ptr_a2a, Tensor src_sorted_a2a, Tensor[] all_weights, int num_layers, int num_heads, int head_dim, float scale) -> Tensor");
   m.def("smart_step_postprocess_cuda(Tensor traj_all_buf, Tensor agent_types, Tensor next_token_idx, Tensor(a!) pos_a, Tensor(b!) head_a, Tensor(c!) head_vector_a, Tensor(d!) pred_traj, Tensor(e!) pred_head, Tensor(f!) next_token_out, Tensor(g!) feat_nxt_in, int q, int nxt, int t_step, int shift, bool compute_next_feat) -> ()");
   m.def("smart_decoder_rollout_cuda(Tensor h_query_0, Tensor[] kv_t_caches, Tensor[] pt2a_kv_caches, Tensor traj_all_buf, Tensor all_token_embs, Tensor agent_types, Tensor static_cat_sum_1, Tensor mask, Tensor(a!) pos_a, Tensor(b!) head_a, Tensor(c!) head_vector_a, Tensor pos_pl, Tensor orient_pl, Tensor ptr_agent, Tensor ptr_pl, Tensor(d!) pred_traj, Tensor(e!) pred_head, Tensor(f!) next_token_out, Tensor[] all_attn_weights, Tensor[] r_t_weights, Tensor[] r_a2a_weights, Tensor[] r_pt2a_weights, Tensor[] x_a_weights, float[] fourier_eps, Tensor[] head_fusion_weights, float[] head_fusion_eps, int H_tok, int num_recurrent, int shift, int t_window, int num_layers, int num_heads, int head_dim, float scale, float a2a_radius, int a2a_max_neighbors, float pl2a_radius, int pl2a_max_neighbors) -> ()");
   m.def("wosac_pack_road_segments_cpu(Tensor poly_x, Tensor poly_y, Tensor poly_lengths, Tensor poly_pt_offsets, Tensor poly_order, Tensor scen_pl_starts, Tensor scen_pl_ends, float cycle_tolerance) -> Tensor[]");
   m.def("match_map_tokens_local_mt_cpu(Tensor chunks_f32, Tensor cos_f32, Tensor sin_f32, Tensor sample_flat_f64, Tensor sample_sq_f64, int cb_handle, int num_workers) -> Tensor");
   m.def("match_tokens_multi_type_step_update_mt_cpu(Tensor cur_x, Tensor cur_y, Tensor cos_cur, Tensor sin_cur, Tensor(a!) prev_pos, Tensor(b!) prev_heading, Tensor cos_f32, Tensor sin_f32, Tensor valid_prev, Tensor agent_types, Tensor agent_center_pos, int handle_veh, int handle_ped, int handle_cyc, Tensor(c!) token_indices, Tensor(d!) token_pos, Tensor(e!) token_heading, int step_idx, int num_workers) -> ()");
   m.def("prepare_scenarios_stage1_cpu(str[] filepaths, int T, int num_historical_steps, int shift, int max_agents, int num_workers) -> Tensor[]", &prepare_scenarios_stage1_cpu);
   m.def("collate_tensors_3slab_cpu(Tensor[] flat_tensors, int[] group_lens, int[] group_modes, int num_workers) -> Tensor[]");
   m.def("wosac_interaction_batch_cuda(Tensor center_x, Tensor center_y, Tensor heading, Tensor valid, Tensor length, Tensor width, Tensor agent_order, Tensor scen_ag_starts, Tensor scen_ag_ends, Tensor eval_to_result, Tensor ref_valid, int E, int R_use, float corner_rounding_factor, float seconds_per_step, bool has_large_scen) -> (Tensor, Tensor, Tensor)");
   m.def("wosac_map_batch_cuda(Tensor sim_x, Tensor sim_y, Tensor sim_heading, Tensor ref_x, Tensor ref_y, Tensor ref_heading, Tensor ref_valid, Tensor length, Tensor width, Tensor eval_indices, Tensor eval_scen_ids, Tensor scen_seg_starts, Tensor scen_seg_ends, Tensor scen_chk_starts, Tensor scen_chk_ends, Tensor st_x, Tensor st_y, Tensor ste_x, Tensor ste_y, Tensor invd, Tensor pidx, Tensor nidx, Tensor flags, Tensor chk_aabb, int R_sim_use, float offroad_threshold) -> (Tensor, Tensor, Tensor, Tensor)");
   m.def("wosac_kin_disp_hist_reduce_cuda(Tensor sim_x, Tensor sim_y, Tensor sim_heading, Tensor ref_x, Tensor ref_y, Tensor ref_heading, Tensor ref_valid, Tensor eval_indices, Tensor eval_is_vehicle, Tensor sim_sd, Tensor ref_sd, Tensor sim_ttc, Tensor ref_ttc, Tensor sim_re, Tensor ref_re, Tensor sim_coll, Tensor ref_coll, Tensor sim_off, Tensor ref_off, int R_use, int R_effective, float seconds_per_step, float[] hist_min, float[] hist_max, int[] hist_bins, float[] hist_smooth, int[] hist_indep) -> Tensor");
 }

TORCH_LIBRARY_IMPL(pufferlib, CPU, m) {
  m.impl("compute_puff_advantage", &compute_puff_advantage_cpu);
  m.impl("interpolate_polylines_batch", &interpolate_polylines_batch_cpu);
  m.impl("match_map_tokens_cpu", &match_map_tokens_cpu);
  m.impl("prepare_map_codebook_cpu", &prepare_map_codebook_cpu);
  m.impl("match_map_tokens_local_cpu", &match_map_tokens_local_cpu);
  m.impl("interp_roads_prepacked_pt0_cpu", &interp_roads_prepacked_pt0_cpu);
  m.impl("finalize_agent_metadata_cpu", &finalize_agent_metadata_cpu);
  m.impl("fourier_embed_eval_cpu", &fourier_embed_eval_cpu);
  m.impl("radius_2d_cpu", &radius_2d_cpu);
  m.impl("smart_edge_attn_cpu", &smart_edge_attn_cpu);
  m.impl("match_tokens_step_cpu", &match_tokens_step_cpu);
  m.impl("prepare_motion_codebook_cpu", &prepare_motion_codebook_cpu);
  m.impl("match_tokens_step_update_cpu", &match_tokens_step_update_cpu);
  m.impl("match_tokens_multi_type_step_update_cpu", &match_tokens_multi_type_step_update_cpu);
  m.impl("center_positions_inplace_cpu", &center_positions_inplace_cpu);
  m.impl("clean_agent_trajectories_cpu", &clean_agent_trajectories_cpu);
  m.impl("signed_distance_to_segments_cpu", &signed_distance_to_segments_cpu);
  m.impl("prepare_road_edge_bvh_cpu", &prepare_road_edge_bvh_cpu);
  m.impl("prepare_road_edge_bvh_from_polylines_cpu", &prepare_road_edge_bvh_from_polylines_cpu);
  m.impl("wosac_distance_to_road_edge_cpu", &wosac_distance_to_road_edge_cpu);
  m.impl("wosac_distance_to_road_edge_bvh_cpu", &wosac_distance_to_road_edge_bvh_cpu);
  m.impl("wosac_distance_to_nearest_object_cpu", &wosac_distance_to_nearest_object_cpu);
  m.impl("wosac_time_to_collision_cpu", &wosac_time_to_collision_cpu);
  m.impl("wosac_histogram_ll_timeseries_cpu", &wosac_histogram_ll_timeseries_cpu);
  m.impl("wosac_kinematic_features_cpu", &wosac_kinematic_features_cpu);
  m.impl("wosac_check_identical_rollouts_cpu", &wosac_check_identical_rollouts_cpu);
  m.impl("wosac_apply_sim_valid_mask_cpu", &wosac_apply_sim_valid_mask_cpu);
  m.impl("wosac_kinematic_features_mt_cpu", &wosac_kinematic_features_mt_cpu);
  m.impl("wosac_interaction_batch_cpu", &wosac_interaction_batch_cpu);
  m.impl("wosac_map_batch_cpu", &wosac_map_batch_cpu);
  m.impl("wosac_displacement_error_mt_cpu", &wosac_displacement_error_mt_cpu);
  m.impl("wosac_histogram_ll_timeseries_mt_cpu", &wosac_histogram_ll_timeseries_mt_cpu);
  m.impl("wosac_histogram_ll_reduce_mt_cpu", &wosac_histogram_ll_reduce_mt_cpu);
  m.impl("smart_build_closed_loop_stage1_cpu", &smart_build_closed_loop_stage1_cpu);
  m.impl("smart_build_closed_loop_finalize_cpu", &smart_build_closed_loop_finalize_cpu);
  m.impl("smart_center_map_batch_cpu", &smart_center_map_batch_cpu);
  m.impl("smart_build_closed_loop_fused_cpu", &smart_build_closed_loop_fused_cpu);
  m.impl("smart_gather_map_slab_cpu", &smart_gather_map_slab_cpu);
  m.impl("wosac_open_loop_scatter_mt_cpu", &wosac_open_loop_scatter_mt_cpu);
  m.impl("wosac_open_loop_init_hist_mt_cpu", &wosac_open_loop_init_hist_mt_cpu);
  m.impl("clone_batch_3slab_cpu", &clone_batch_3slab_cpu);
  m.impl("wosac_zero_f32_mt_cpu", &wosac_zero_f32_mt_cpu);
  m.impl("wosac_pack_road_segments_cpu", &wosac_pack_road_segments_cpu);
  m.impl("match_map_tokens_local_mt_cpu", &match_map_tokens_local_mt_cpu);
  m.impl("match_tokens_multi_type_step_update_mt_cpu", &match_tokens_multi_type_step_update_mt_cpu);
  m.impl("collate_tensors_3slab_cpu", &collate_tensors_3slab_cpu);
}

}
