# Benchmarks

Full-scale validation speed, memory, and parity comparison between unmodified upstream [`boschresearch/behavior-bench`](https://github.com/boschresearch/behavior-bench) and `behavior-benchX` across all official benchmark splits (`interactive1k`, `random1k`, WOMD validation, and nuPlan Val14).

## Full 2,000-Map Benchmarks (`interactive1k` + `random1k`, Hardware-Adaptive Auto Defaults)

Measured on dual Intel Xeon Platinum 8352V (64 physical cores pinned for CPU runs) and an exclusive NVIDIA GeForce RTX 4090 (24 GiB, zero co-resident GPU processes) in `algo_exact` mode with zero manual tuning of workers, devices, or batch sizes:

### CPU Closed-Loop & WOSAC 32-Rollout (Full 2,000 Official Maps)

| Workload | Auto Config | Upstream (32-core / 1-core sum) | `behavior-benchX` | Speedup vs. 32c (vs. 1c) | Parity vs. Upstream |
|---|---|---:|---:|---:|---|
| Closed-loop `idm_vs_idm` (2,000 maps) | `24w` in-process C threads | 165.71 s / 4,264.56 s | **0.866 s** | **191.37× (4,925×)** | Exact behavior counts, `0.0` drift |
| Closed-loop `pdm_vs_idm` (2,000 maps) | `48w` in-process C threads | 512.91 s / 14,338.67 s | **2.517 s** | **203.76× (5,696×)** | Exact behavior counts, `0.0` drift |
| WOSAC 32-rollout CPU det (1,828 unique sc / 85,889 agents) | `24w` CPU C++ kernels | 4,248.67 s / 58,727.5 s | **2.087 s** | **2,036.3× (28,146×)** | `0` NaN mismatches, max ADE diff `1.20e-05` |
| WOSAC 32-rollout CPU stoch (1,828 unique sc / 85,889 agents) | `24w` CPU C++ kernels | 3,051.94 s / 62,131.8 s | **3.245 s** | **940.59× (19,149×)** | Max meta diff `4.17e-05`, max ADE diff `1.20e-05` |

### GPU SMART Prediction & WOSAC 32-Rollout (Full 2,000 Official Maps, Exclusive RTX 4090)

| Workload | Upstream | `behavior-benchX` (`auto`) | Speedup | Peak VRAM (orig → X) | Parity vs. Upstream |
|---|---|---:|---:|---:|---|
| SMART 16-step GPU (`interactive1k`, 1,000 maps) | `CHUNK_SIZE=50` default: **OOM** at chunk 18/20 (`>24 GiB`) | **3.135 s** infer (`bs=128`, `0` retries) | PASS vs. OOM | OOM (`>23.5 GiB`) → **7,363 MiB** | `0.0` L2 diff (`bs=128` vs. `bs=4`) |
| SMART 16-step GPU (`random1k`, 1,000 maps) | `CHUNK_SIZE=50`: 35.08 s infer (35.48 s w/ collate) | **2.391 s** infer (`2.784 s` w/ collate) | **14.67×** infer (**12.75×** w/ collate) | 13,710 → **6,142 MiB** (**2.23×** lower) | `ΔADE 1.08e-05`, `ΔFDE 4.70e-05` |
| SMART 16-step GPU (full 2,000 maps, 91,399 agents) | `bs=1`: 714.28 s / `bs=4`: 194.76 s infer | **5.526 s** infer (**12.55 s** E2E w/ prep+collate) | **129.27×** (`bs=1`) / **35.25×** (`bs=4`) | — | `ΔADE 9.13e-07`, `ΔFDE 3.18e-05` |
| WOSAC 32-rollout GPU det (1,828 unique sc) | 2,848.15 s total (1 OOM scenario) | **51.71 s** total (`0` OOM) | **55.08×** (metrics **33.48×**) | 18,044 → **194.5 MiB** | Max ADE diff `1.24e-05` |
| WOSAC 32-rollout GPU stoch (1,828 unique sc) | 2,785.43 s total (1 OOM scenario) | **74.89 s** total (`0` OOM) | **37.20×** (metrics **17.64×**) | 18,044 → **2,183 MiB** | Max ADE diff `1.20e-05` |

## Single-Threaded Subsystem & Historical Paired Breakdown

### Setup

- CPU workloads: single-threaded (`OMP_NUM_THREADS=1`), median and `[min, max]` of 3 back-to-back paired repetitions
- GPU workloads: single NVIDIA GeForce RTX 4090 (`OMP_NUM_THREADS=1`), pure PyTorch `max_memory_allocated()` peak VRAM
- Numerical contract: single `algo_exact` mode matching upstream simulation and metric definitions

## 1. C Drive Simulator

| Dataset | Parity Scope | Active Agents | Max Pos / Head / Rew / Obs Diff | Term / Trunc Mismatch | Init / Rollout Speedup | Total Speedup (orig → X) |
|---|---|---:|---|---:|---:|---:|
| Official `interactive1k` | 1,000 maps | 23,259 | `0.0` / `0.0` / `0.0` / `0.0` | 0 / 0 | 8.88× / 2.05× | **3.82×** (23.58 s → 6.17 s) |
| Official `random1k` | 1,000 maps | 16,070 | `0.0` / `0.0` / `0.0` / `0.0` | 0 / 0 | 10.39× / 1.98× | **4.06×** (18.85 s → 4.64 s) |
| WOMD Validation | 44,097 maps (44,072 active) | 489,653 | `0.0` / `0.0` / `0.0` / `0.0` | 0 / 0 | 11.36× / 1.94× | **4.93×** (12.31 s → 2.50 s, 750 stratified) |

## 2. Official Closed-Loop Evaluator (50 Maps × 3 Repeats)

| Dataset | Planner vs. Traffic | Max Rew / GoalDist / Align Diff | Discrete Mismatch | Upstream Median | `behavior-benchX` Median | Speedup |
|---|---|---|---:|---:|---:|---:|
| `interactive1k` | `idm_vs_idm` | `0.0` / `0.0` / `0.0` | 0 | 74.54 s | 0.97 s | **76.64×** |
| `interactive1k` | `constant_velocity_vs_idm` | `0.0` / `0.0` / `0.0` | 0 | 73.29 s | 1.03 s | **71.02×** |
| `interactive1k` | `pdm_vs_idm` | `0.0` / `0.0` / `0.0` | 0 | 548.14 s | 73.57 s | **7.45×** |
| `random1k` | `idm_vs_idm` | `0.0` / `0.0` / `0.0` | 0 | 44.25 s | 0.63 s | **70.73×** |
| `random1k` | `constant_velocity_vs_idm` | `0.0` / `0.0` / `0.0` | 0 | 50.39 s | 0.67 s | **74.98×** |
| `random1k` | `pdm_vs_idm` | `0.0` / `0.0` / `0.0` | 0 | 336.69 s | 41.30 s | **8.15×** |

## 3. WOSAC 32-Rollout Realism Scoring

### CPU (Paired 32 Maps × 3 Repeats; Full Split Run Verified)

| Dataset | Full Split (`X`) | Paired Total (orig → X) | Speedup | Max Meta Diff | Max ADE Diff |
|---|---|---:|---:|---:|---:|
| `interactive1k` | 1,000 maps in 20.88 s (meta `0.6808`) | 548.39 s → 0.69 s | **796.75×** | `0.0e+00` | `1.14e-06` |
| `random1k` | 1,000 maps in 17.23 s (meta `0.6747`) | 449.49 s → 0.59 s | **757.11×** | `0.0e+00` | `4.98e-07` |
| WOMD Validation | 746 maps in 11.17 s (meta `0.6800`) | 275.25 s → 0.49 s | **559.79×** | `0.0e+00` | `0.00e+00` |

### GPU (RTX 4090, Paired 64 Maps × 3 Repeats)

| Dataset | Paired Total (orig → X) | Speedup | Peak VRAM (orig → X) | Max Meta Diff | Max ADE Diff |
|---|---:|---:|---:|---:|---:|
| `interactive1k` | 155.91 s → 1.81 s | **85.91×** | 3,150.4 → 160.4 MiB (**19.64×** lower) | `0.0e+00` | `3.76e-06` |
| `random1k` | 104.60 s → 1.76 s | **59.42×** | 1,135.0 → 143.9 MiB (**7.89×** lower) | `0.0e+00` | `1.34e-06` |
| WOMD Validation | 89.56 s → 1.98 s | **45.29×** | 1,294.6 → 95.8 MiB (**13.51×** lower) | `0.0e+00` | `4.13e-07` |

- Stochastic 32-rollout GPU verification (`interactive1k`, 64 maps × 3 with distinct noisy rollouts): metrics **8.99×** faster (`24.69 s → 2.75 s`), peak VRAM **7.17×** lower (`3,150.4 → 439.5 MiB`), max meta diff `4.77e-06`, max ADE diff `3.74e-06`.

## 4. SMART 16-Step Autoregressive Prediction (`SMART_epoch_030.pt`, `bs=4`, RTX 4090)

| Dataset | 300-Map Parity (Agents / ADE / FDE / `<1e-4 m`) | CPU Prep (20×3) | GPU Infer (100×3) | E2E Total (20×3, orig → X) | Peak Infer VRAM |
|---|---|---:|---:|---:|---:|
| `interactive1k` | 15,181 / `0.0` / `0.0` / 99.9934% | **430.65×** | **10.25×** | **162.65×** (121.32 s → 0.75 s) | 1,429.7 → 1,325.2 MiB |
| `random1k` | 12,569 / `0.0` / `0.0` / 100.0000% | **310.85×** | **7.14×** | **93.76×** (84.44 s → 0.90 s) | 1,117.2 → 1,036.7 MiB |
| WOMD Validation | 10,575 / `0.0` / `0.0` / 100.0000% | **316.46×** | **7.05×** | **84.43×** (59.86 s → 0.71 s) | 943.0 → 862.9 MiB |

## 5. nuPlan Val14 Integration (`[nuplan]`)

Measured on 100 nuPlan Val14 scenarios (5,000 external observation steps × 3 repeats):

- Parity: `0` binary SHA-256 mismatches, `0.0` max observation L1 and hash diff.
- Timing (orig → X): init **54.43×** (`4.49 s → 0.082 s`), observation step **1.72×** (`0.039 s → 0.023 s`), total **43.06×** (`4.53 s → 0.105 s`).

## 6. CPU, PDM Evaluator, WOSAC, SMART & WOMD Follow-Up Optimizations (vs. `08aa2a2078`)

Paired 3-repeat medians (`[min, max]` verified) on identical CPU hardware (`OMP_NUM_THREADS=1` unless noted) in single `algo_exact` mode with zero accuracy or discrete-decision degradation:

| Subsystem & Workload | Parity (vs. `08aa2a2078`) | Baseline Median | Optimized Median | Speedup | Peak RSS (Base → Opt) |
|---|---|---:|---:|---:|---:|
| C Drive Simulator `interactive1k` 1,000m (cold / warm init) | `0.0` obs/rew/IDM diff, `0` term/trunc | 3.43 s / 2.70 s | 1.26 s / 0.167 s | **2.73× / 16.23×** | 3,654 → 2,641 MiB (**1.38×** lower) |
| C Drive Simulator `random1k` 1,000m (cold / warm init) | `0.0` obs/rew/IDM diff, `0` term/trunc | 2.80 s / 2.15 s | 1.06 s / 0.135 s | **2.65× / 15.96×** | 3,031 → 2,176 MiB (**1.39×** lower) |
| Evaluator `pdm_vs_idm` (`gb=1`, default) `interactive1k` 50m (1t) | `0` discrete mismatch, `0.0` rew/gd/align | 75.02 s | 10.60 s | **7.08×** (plan **8.02×**) | 684 → 688 MiB |
| Evaluator `pdm_vs_idm` (`gb=1`, default) `random1k` 50m (1t) | `0` discrete mismatch, `0.0` rew/gd/align | 42.33 s | 6.03 s | **7.02×** (plan **8.08×**) | 662 → 666 MiB |
| Evaluator `pdm_vs_idm` (`gb=1`, default) `interactive1k` 50m (8t) | `0` discrete mismatch, `0.0` rew/gd/align | 74.47 s | 5.23 s | **14.23×** (plan **18.81×**) | 684 → 689 MiB |
| Evaluator `pdm_vs_idm` (`gb=3`) `interactive1k` 50m (1t) | `0` discrete mismatch, `0.0` rew/gd/align | 6.14 s | 5.13 s | **1.20×** | 673 → 677 MiB |
| WOSAC 32-Rollout CPU `interactive1k` 32m (det / stoch, 1t) | `0.0e+00` across all 18 metrics | 0.413 s / 4.122 s | 0.124 s / 0.932 s | **3.31× / 4.43×** | 1,071 → 939 MiB (**1.14×** lower) |
| WOSAC 32-Rollout CPU `random1k` 32m (det / stoch, 1t) | `0.0e+00` across all 18 metrics | 0.379 s / 3.756 s | 0.110 s / 0.864 s | **3.46× / 4.35×** | 1,025 → 887 MiB (**1.16×** lower) |
| SMART CPU `interactive1k` (`bs=4` / `bs=1`, 1t) | `0` token mismatch, `0.0` traj/head diff | 6.33 s / 1.22 s | 2.30 s / 0.569 s | **2.75× / 2.14×** | 1,497 → 791 MiB (**1.89×** lower) |
| SMART CPU `random1k` (`bs=4` / `bs=1`, 1t) | `0` token mismatch, `0.0` traj/head diff | 5.42 s / 0.778 s | 1.77 s / 0.421 s | **3.06× / 1.85×** | 1,694 → 801 MiB (**2.12×** lower) |
| SMART CPU `interactive1k` (`bs=4`, 8t) | `0` token mismatch, `0.0` traj/head diff | 1.71 s | 1.25 s | **1.37×** (map enc **1.87×**) | 1,522 → 797 MiB (**1.91×** lower) |
| WOMD v1.3.1 TFRecord shard 0 (286 recs, 250.5 MiB, CRC / full extract) | `0` record/lane/edge diffs | 38.68 s / 41.60 s | 0.218 s / 2.19 s | **177.73× / 19.02×** | 810 → 815 MiB |

## Reproducing Locally

Run local timing and parity benchmarks with [benchmark_behavior_benchx.py](benchmark_behavior_benchx.py):

```bash
python benchmarks/benchmark_behavior_benchx.py
```
