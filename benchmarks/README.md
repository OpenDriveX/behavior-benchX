# Benchmarks

Full-split closed-loop evaluation, SMART prediction, WOSAC 32-rollout realism scoring, and external PyTorch policy speed, VRAM, and parity comparison between unmodified upstream [`boschresearch/behavior-bench`](https://github.com/boschresearch/behavior-bench) and `behavior-benchX`.

## 1. Environment & Methodology

- **CPU hardware**: 48 pinned physical cores on dual Intel Xeon Platinum 8352V (72c/144t); host background load `< 0.3%` on selected cores.
- **GPU hardware**: single 100% exclusive NVIDIA GeForce RTX 4090 (24 GiB) per run, continuously verified by a GPU process watchdog (`foreign_poll_hits == 0`, `CLEAN_PASS`, 27,619+ zero-interference polls on upstream PPO/CondPPO runs).
- **Software & commits**: Python 3.13, PyTorch 2.16.0+cu132, CUDA 13.2; `behavior-benchX` (`569a092e`) vs. unmodified `boschresearch/behavior-bench`.
- **Datasets**: full official 2,000 maps — `interactive1k` (1,000 strongly interactive WOMD validation maps) + `random1k` (1,000 random WOMD validation maps).
- **Control-variable separation**: pure simulator/evaluator engine speedups (CPU IDM/PDM, official GPU PPO/CondPPO, and external PyTorch ResMLP with identical unmodified model weights) are reported separately from workloads that also accelerate neural inference (`SMART_epoch_030.pt`), where preprocessing, collation, and model forward time are broken out explicitly.

## 2. Full 2,000-Map Closed-Loop Evaluation (Built-in CPU & Official GPU Policies)

### CPU Closed-Loop (`IDM` and `PDM`, 48 Pinned Physical Cores, Full 2,000 Maps)

| Policy | Split | Upstream Default (1-proc) | Upstream Tuned (48-proc Wall / 1p Sum) | `behavior-benchX` (`auto`) | Speedup vs. 48-proc (vs. 1-proc) | Parity (Goal / Coll / At-Fault / Offroad / Reward) |
|---|---|---:|---:|---:|---:|---|
| **`IDM vs. IDM`** | `interactive1k` (1,000) | 1,356.18 s | 59.57 s / 1,783.82 s | **0.323 s** | **184.7×** (**4,205×**) | Exact (`207/42/22/65`, `-0.599409`, `0.00` diff) |
| **`IDM vs. IDM`** | `random1k` (1,000) | 1,102.74 s | 48.99 s / 1,376.04 s | **0.305 s** | **160.8×** (**3,619×**) | Exact (`574/32/16/29`, `-0.059724`, `0.00` diff) |
| **`IDM` Total** | **2,000 maps** | **2,458.92 s** | **108.56 s** / 3,159.86 s | **0.627 s** | **173.1×** (**3,920×**) | **2,000 / 2,000 bit-exact (`0.00` diff)** |
| **`PDM vs. IDM`** | `interactive1k` (1,000) | 6,021.01 s | 195.72 s / 6,864.40 s | **1.401 s** | **139.8×** (**4,299×**) | Exact (`362/36/22/33`, `-1.284048`, `0.00` diff) |
| **`PDM vs. IDM`** | `random1k` (1,000) | 4,389.84 s | 140.16 s / 5,056.86 s | **1.132 s** | **123.8×** (**3,878×**) | Exact (`0.00` diff across all counts & reward) |
| **`PDM` Total** | **2,000 maps** | **10,410.85 s** | **335.88 s** / 11,921.26 s | **2.533 s** | **132.6×** (**4,111×**) | **2,000 / 2,000 bit-exact (`0.00` diff)** |

### Official GPU RL Policies (`PPO` & `CondPPO`, Exclusive RTX 4090, Full 2,000 Maps Each)

| Official Policy | Split | Upstream GPU Wall | `behavior-benchX` (`auto`) Wall | Speedup | Peak VRAM (Up → X) | Parity (Goal / Coll / At-Fault / Offroad / Reward) |
|---|---|---:|---:|---:|---:|---|
| **`PPO`** | `interactive1k` (1,000) | 9,813.00 s (2.73 h) | **9.657 s** | **1,016.2×** | 10.49 → 11.33 MiB | Exact (`644/46/30/67`, `-1.989146`, `0.00` diff) |
| **`PPO`** | `random1k` (1,000) | 8,015.58 s (2.23 h) | **8.718 s** | **919.5×** | 10.49 → 11.33 MiB | Exact (`891/18/8/2`, `-0.591084`, `0.00` diff) |
| **`PPO` Total** | **2,000 maps** | **17,828.58 s (4.95 h)** | **18.374 s** | **970.31×** | **11.33 MiB** | **2,000 / 2,000 bit-exact (`0.00` diff)** |
| **`CondPPO`** | `interactive1k` (1,000) | 10,094.03 s (2.80 h) | **10.295 s** | **980.5×** | 10.57 → 11.41 MiB | Exact (`190/35/22/79`, `-1.738116`, `0.00` diff) |
| **`CondPPO`** | `random1k` (1,000) | 8,181.76 s (2.27 h) | **9.569 s** | **855.1×** | 10.57 → 11.41 MiB | Exact (`669/41/26/14`, `-0.048943`, `0.00` diff) |
| **`CondPPO` Total** | **2,000 maps** | **18,275.79 s (5.08 h)** | **19.864 s** | **920.06×** | **11.41 MiB** | **2,000 / 2,000 bit-exact (`0.00` diff)** |

## 3. External PyTorch Policy Closed-Loop Breakdown (Full 2,000 Maps, Exclusive RTX 4090)

Identical unmodified 180K-parameter PyTorch `ResMLP` policy (`obs_dim=1151`, `FP32`, identical weights) stepped through unmodified upstream vs. `behavior-benchX`:

| Split | Upstream Total (Model GPU / Non-Model Engine) | `behavior-benchX` Total (Model GPU / Non-Model Engine) | E2E Speedup | Non-Model Engine Speedup | Parity (Counts & Reward) |
|---|---:|---:|---:|---:|---|
| `interactive1k` (1,000) | 421.48 s (9.99 s / 411.50 s) | **4.561 s** (1.285 s / **3.276 s**) | **92.41×** | **125.60×** | Exact (`0/428/195/490`, `-0.956799`, `0.0` diff) |
| `random1k` (1,000) | 460.41 s (12.88 s / 447.52 s) | **4.576 s** (1.320 s / **3.257 s**) | **100.61×** | **137.41×** | Exact (`8/248/127/635`, `-0.739458`, `0.0` diff) |
| **Combined 2,000 Maps** | **881.89 s** (22.87 s / **859.02 s**) | **9.137 s** (2.604 s / **6.533 s**) | **96.52×** | **131.49×** | **2,000 / 2,000 bit-exact (`0.00` diff)** |

## 4. Official `SMART_epoch_030.pt` 16-Step GPU Prediction (Full 2,000 Maps, 153,122 Agents)

Both preprocessing/data-loading acceleration and fused GPU model inference acceleration are reported explicitly:

| Split (Agents) | Upstream `bs=4` (Prep / Collate / Infer / E2E) | `behavior-benchX` `auto` `bs=128` (Prep / Collate / Infer / E2E) | E2E Speedup | Infer Speedup | Peak VRAM (Up → X) | Parity |
|---|---:|---:|---:|---:|---:|---|
| `interactive1k` (73,836) | 2,004.10 s / 0.86 s / 90.43 s / **2,095.45 s** | **0.459 s** / **0.335 s** / **0.599 s** / **1.399 s** | **1,497.8×** | **151.0×** | 791 → 1,759 MiB | `bs128 vs bs4 = 0.0` (`ds[i] == load_batch` 50/50 exact) |
| `random1k` (79,286) | 2,166.54 s / 0.85 s / 144.61 s / **2,312.13 s** | **0.486 s** / **0.371 s** / **0.971 s** / **1.836 s** | **1,259.3×** | **148.9×** | 1,271 → 2,868 MiB | `bs128 vs bs4 = 0.0` (`ds[i] == load_batch` 50/50 exact) |
| **Combined 2,000 Maps** | **4,170.64 s** / 1.71 s / **235.04 s** / **4,407.58 s** | **0.945 s** / **0.706 s** / **1.570 s** / **3.235 s** | **1,362.5×** | **149.7×** | — | Fused CUDA vs. pure PyTorch GPU: `ADE = 0.000000` (1,531/1,531 agents, 0 token flips) |

## 5. WOSAC 32-Rollout Realism Scoring (Full Split, Exclusive RTX 4090 & 48-Core CPU)

| Split (Scenarios / Agents) | Mode | Upstream GPU (Metrics / 14p Total / 1p Equiv) | `behavior-benchX` GPU (Metrics / Total) | Speedup (Metrics / Total vs. 14p) | Peak VRAM (Up → X) | Parity (982 Matched Scenarios) |
|---|---|---:|---:|---:|---:|---|
| `random1k` (983 sc / 38,602 ag) | Det | 218.25 s / 358.69 s / 1,823.23 s | **0.050 s** / **2.408 s** | **4,365×** / **148.9×** | 5,285 → **114.7 MiB** (**46.1×** lower) | `mean_meta_diff = 1.59e-6`, `mean_ade_diff = 1.99e-7` |
| `random1k` (983 sc / 38,602 ag) | Stoch | 218.53 s / 358.97 s / 1,823.50 s | **0.144 s** / **2.502 s** | **1,516×** / **143.4×** | 5,285 → **1,156.7 MiB** (**4.6×** lower) | `mean_meta_diff = 1.73e-6`, `mean_ade_diff = 9.60e-8` |
| `interactive1k` (1,000 disambig. sc / 34,372 ag) | Det / Stoch | — | **0.043 s** / **2.198 s** (Det)<br>**0.074 s** / **2.230 s** (Stoch) | — | **90.8 MiB** / **802.0 MiB** | CPU 48-core total: **0.348 s** Det / **0.431 s** Stoch |

## 6. nuPlan Val14 Integration (`[nuplan]`)

Measured on 100 nuPlan Val14 scenarios (5,000 external observation steps × 3 repeats): `0` binary SHA-256 mismatches, `0.0` max observation L1 diff; init **54.43×** (`4.49 s → 0.082 s`), observation step **1.72×**, total **43.06×** (`4.53 s → 0.105 s`).

## 7. Reproducing Locally

```bash
python benchmarks/benchmark_behavior_benchx.py
```
