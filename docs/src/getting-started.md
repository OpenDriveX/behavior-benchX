# Getting started

This page walks through installing PufferDrive from source, building the native extensions, and running a first training job.

## Prerequisites
- Python 3.11+ with [`uv`](https://docs.astral.sh/uv/) (recommended) or `venv`.
- A C/C++ toolchain (`gcc`/`clang`, `cmake>=3.24`, `ninja`) for building the bundled native extensions.
- [PyTorch](https://pytorch.org/) installed inside your environment (managed via `pyproject.toml` / `uv.lock`).

## Installation
The repository preserves full upstream git history (~445 MiB) without rewriting history or requiring Git LFS. Use a blobless or shallow clone to minimize download size:

```bash
# Recommended: partial blobless clone (full history, minimal download)
git clone --filter=blob:none <repo-url>
# Or shallow clone for building/running only:
# git clone --depth=1 <repo-url>

cd behavior-benchX
uv sync --extra dev
source .venv/bin/activate
```

### When to rebuild the extension
- Native C/C++/CUDA extensions are built automatically via `CMakeLists.txt` and `scikit-build-core`. Re-run `uv pip install --no-build-isolation --no-deps --reinstall -e .` after changing C/C++/CUDA sources under `csrc/` (e.g., `csrc/ocean/drive/drive.h`, `binding.c`, `csrc/extensions/`).
- Pure Python edits under `src/pufferlib/` do not require a rebuild; just restart your Python process.

## Verify the setup
Once map binaries are available (see [Data](data.md)), launch a quick training run to confirm the environment, data, and bindings are wired up correctly:

```bash
puffer train puffer_drive
```

For multi-node training (only uses Data Parallelism with torch ddp)
```bash
torchrun --standalone --nnodes=1 --nproc-per-node=6 -m puffer train puffer_drive
```

If map binaries are missing, follow the steps in [Data](data.md) to generate them before training. See [Visualizer](visualizer.md) for rendering runs and [Evaluation](evaluation.md) for benchmark commands.


## Logging with Trackio

Enable local experiment tracking with [Trackio](https://github.com/gradio-app/trackio) using the built-in CLI flags (`trackio` is already declared in `pyproject.toml`):

```bash
puffer train puffer_drive --trackio --trackio-project pufferdrive --trackio-group local-dev
```

- Add `--trackio` to enable logging (`--wandb` and `--neptune` remain supported as deprecated aliases); `--trackio-project`, `--trackio-group`, and `--trackio-space-id` configure the project and optional sync destination.
- Set `TRACKIO_DIR=/path/to/trackio` to isolate local SQLite databases and media artifacts. Evaluation helpers (`src/pufferlib/utils.py`) log WOSAC/human-replay metrics and rendered videos automatically when Trackio logging is enabled.
