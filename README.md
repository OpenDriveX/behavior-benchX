<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/logo-light.png">
    <img alt="behavior-benchX" src="docs/assets/logo-light.png" width="440">
  </picture>
</p>

<p align="center">
  <a href="https://pypi.org/project/behavior-benchX/"><img src="https://img.shields.io/pypi/v/behavior-benchX" alt="PyPI" /></a>
  <img src="https://img.shields.io/badge/python-3.11+-important" alt="Python version" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0--only-red.svg" alt="License: AGPL-3.0-only" /></a>
  <a href="https://arxiv.org/pdf/2605.10034"><img src="https://img.shields.io/badge/arXiv-2605.10034-b31b1b.svg" alt="BehaviorBench Paper" /></a>
</p>

<p align="center">
  <img alt="BehaviorBenchX interactive1k closed-loop speed comparison" src="docs/assets/benchmark.png" width="680">
</p>

## BehaviorBenchX: Accelerated Autonomous Driving Behavior Benchmark

`BehaviorBenchX` is a drop-in fork of [`boschresearch/behavior-bench`](https://github.com/boschresearch/behavior-bench) and [`Emerge-Lab/PufferDrive`](https://github.com/Emerge-Lab/PufferDrive) for closed-loop planning, WOSAC distributional realism, SMART trajectory prediction, and RL training. Key features are:

- **Fast**: [7.5-76.6x faster closed-loop evaluation](benchmarks/README.md), 3.8-4.9x faster C simulation, 45-86x faster GPU WOSAC scoring (up to 19.6x lower VRAM), and 84-163x faster SMART end-to-end prediction
- **Drop-in compatible**: keeps `import pufferlib`, built-in planners (`PDM`, `SMART`, `PPO`, `IDM`, constant-velocity), and bundled checkpoints in [weights/](weights/) (`simple_ppo.pt`, `conditioned_ppo.pt`, `SMART_epoch_030.pt`)
- **Verified parity**: zero discrete mismatch against upstream in `algo_exact` across official `interactive1k`, `random1k`, and WOMD validation splits
- **nuPlan support**: runs closed-loop nuPlan evaluation through `nuplan-devkitX`

See [Getting Started](docs/src/getting-started.md) and the guides in [docs/guides/](docs/guides/).

## Installation

```bash
# With uv
uv pip install behavior-benchx

# Or pip
pip install behavior-benchx

# With optional nuPlan integration
pip install "behavior-benchx[nuplan]"
```

Because the repository retains full upstream git history (~445 MiB), use a blobless clone when installing from source:

```bash
git clone --filter=blob:none https://github.com/OpenDriveX/behavior-benchX.git
cd behavior-benchX
uv sync --extra dev
```

## Usage

Point `DRIVE_BINARIES_DATA_ROOT` to your map binaries, then run closed-loop evaluation, WOSAC realism scoring, or PufferRL PPO training:

```bash
export DRIVE_BINARIES_DATA_ROOT=/path/to/binaries

# Closed-loop evaluation (SMART ego vs. IDM traffic)
python -m pufferlib.ocean.benchmark.eval \
  --planner.type smart --planner.smart.weights-path weights/SMART_epoch_030.pt --map-ids 0-10

# WOSAC 32-rollout realism evaluation
python -m pufferlib.ocean.benchmark.eval_realism --planner.type idm --map-ids 0-19

# PufferRL PPO training with local Trackio logging
puffer train puffer_drive --trackio
```

## Documentation

Guides cover [getting started](docs/src/getting-started.md), [planner evaluation](docs/guides/EVALUATION.md), [WOSAC realism](docs/guides/REALISM_EVALUATION.md), [benchmark splits](docs/guides/BENCHMARK.md), [RL training](docs/guides/TRAINING.md), [SMART prediction](docs/guides/PREDICTION.md), [nuPlan integration](docs/guides/NUPLAN.md), and [full benchmarks](benchmarks/README.md).

## Acknowledgments

- [BehaviorBench](https://github.com/boschresearch/behavior-bench)
- [PufferDrive](https://github.com/Emerge-Lab/PufferDrive)
- [PufferLib](https://github.com/PufferAI/PufferLib)
- [nuplan-devkitX](https://github.com/OpenDriveX/nuplan-devkitX)

## License

Upstream [`boschresearch/behavior-bench`](https://github.com/boschresearch/behavior-bench) and this fork (modified in 2026) are licensed under the [GNU Affero General Public License (`AGPL-3.0-only`)](LICENSE).

Upstream BehaviorBench study: **Beyond Self-Play and Scale: A Behavior Benchmark for Generalization in Autonomous Driving** (*NeurIPS*, 2026, [PDF](https://arxiv.org/pdf/2605.10034)).

```bibtex
@software{pufferdrive2025github,
  author = {Daphne Cornelisse* and Spencer Cheng* and Pragnay Mandavilli and Julian Hunt and Kevin Joseph and Waël Doulazmi and Aditya Gupta and Eugene Vinitsky},
  title  = {{PufferDrive}: A Fast and Friendly Driving Simulator for Training and Evaluating {RL} Agents},
  url    = {https://github.com/Emerge-Lab/PufferDrive},
  year   = {2025},
}
```
