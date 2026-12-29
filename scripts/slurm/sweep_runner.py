# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Local Trackio-backed hyperparameter sweep runner (replaces legacy WandB agent).

Supports running a single trial or iterating over a JSON/YAML list or Cartesian grid of
hyperparameter dictionaries, forwarding local-only Trackio flags to ``puffer train``.
Manual trailing CLI flags take precedence over sweep parameters.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


def _load_sweep_trials(config_path: str | None) -> list[dict[str, Any]]:
    """Load trial parameter dicts from a JSON or YAML file (single dict, list, or grid)."""
    if not config_path:
        return [{}]
    path = Path(config_path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        import yaml

        raw = yaml.safe_load(text)
    else:
        raw = json.loads(text)

    if isinstance(raw, list):
        return [dict(item) for item in raw]
    if isinstance(raw, dict):
        if "trials" in raw and isinstance(raw["trials"], list):
            return [dict(item) for item in raw["trials"]]
        if "grid" in raw and isinstance(raw["grid"], dict):
            keys = list(raw["grid"].keys())
            value_lists = [
                v if isinstance(v, list) else [v] for v in (raw["grid"][k] for k in keys)
            ]
            return [dict(zip(keys, combo)) for combo in itertools.product(*value_lists)]
        return [dict(raw)]
    raise ValueError(f"Unsupported sweep config structure in {config_path}: {type(raw).__name__}")


def _flatten_params(params: dict[str, Any], prefix: str = "") -> list[tuple[str, Any]]:
    """Recursively flatten nested config dicts into dot-notation ``(key_path, value)`` pairs."""
    items: list[tuple[str, Any]] = []
    for key, value in params.items():
        key_path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            items.extend(_flatten_params(value, key_path))
        else:
            items.append((key_path, value))
    return items


def build_train_command(
    trial_params: dict[str, Any],
    *,
    env_name: str = "puffer_drive",
    trackio_project: str = "puffer-drive",
    trackio_group: str | None = None,
    trackio_dir: str | None = None,
    run_name: str | None = None,
    manual_args: list[str] | None = None,
) -> list[str]:
    """Combine high-priority manual args with low-priority sweep params for ``puffer train``."""
    manual_args = list(manual_args or [])
    cmd = ["puffer", "train", env_name]
    cmd.extend(manual_args)
    cmd.extend(["--trackio", "--trackio-project", trackio_project])
    if trackio_group:
        cmd.extend(["--trackio-group", trackio_group])
    if trackio_dir:
        cmd.extend(["--trackio-dir", trackio_dir])
    if run_name:
        cmd.extend(["--trackio-name", run_name])

    manual_flags = {arg.split("=", 1)[0].replace("_", "-") for arg in manual_args if arg.startswith("--")}
    for key_path, value in _flatten_params(trial_params):
        clean_key = key_path.replace("_", "-")
        flag_name = f"--{clean_key}"
        if flag_name in manual_flags:
            print(
                f"[IGNORING] Sweep param '{key_path}' (Value: {value}) "
                f"because '{flag_name}' was passed manually."
            )
            continue
        cmd.append(flag_name)
        cmd.append(str(value))
    return cmd


def run_trial(
    trial_params: dict[str, Any],
    *,
    env_name: str,
    trackio_project: str,
    trackio_group: str | None,
    trackio_dir: str | None,
    run_name: str | None,
    manual_args: list[str],
    dry_run: bool = False,
) -> list[str]:
    """Execute one local sweep trial via ``puffer train`` with isolated Trackio env vars."""
    env = os.environ.copy()
    env["TRACKIO_LOGBOOK_AUTONOTE"] = "0"
    if trackio_dir:
        resolved = str(Path(trackio_dir).expanduser().resolve())
        env["TRACKIO_DIR"] = resolved

    cmd = build_train_command(
        trial_params,
        env_name=env_name,
        trackio_project=trackio_project,
        trackio_group=trackio_group,
        trackio_dir=trackio_dir,
        run_name=run_name,
        manual_args=manual_args,
    )
    print(f"Final Command: {' '.join(cmd)}")
    if dry_run:
        return cmd
    try:
        subprocess.run(cmd, check=True, env=env)
    except subprocess.CalledProcessError as exc:
        print(f"Training failed with error: {exc}")
        sys.exit(exc.returncode or 1)
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Trackio-backed hyperparameter sweep runner")
    parser.add_argument("--sweep-config", type=str, default=None, help="JSON/YAML file with trial dict, list, or grid")
    parser.add_argument("--env", type=str, default="puffer_drive", help="PufferLib environment name")
    parser.add_argument("--trackio-project", type=str, default="puffer-drive")
    parser.add_argument("--trackio-group", type=str, default=None)
    parser.add_argument("--trackio-dir", type=str, default=None, help="Local directory for Trackio SQLite storage")
    parser.add_argument("--run-name", type=str, default=None, help="Optional base Trackio run name")
    parser.add_argument("--trial-index", type=int, default=None, help="Run only this 0-based trial index (e.g. SLURM_ARRAY_TASK_ID)")
    parser.add_argument("--count", type=int, default=1, help="Number of trials to execute starting from --trial-index (default: 1)")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing training")

    args, manual_args = parser.parse_known_args()
    trials = _load_sweep_trials(args.sweep_config)

    if args.trial_index is not None:
        if args.trial_index < 0:
            raise ValueError(f"--trial-index must be non-negative, got {args.trial_index}")
        start_idx = args.trial_index
    else:
        slurm_array_id = os.environ.get("SLURM_ARRAY_TASK_ID")
        start_idx = int(slurm_array_id) if slurm_array_id is not None and slurm_array_id.isdigit() else 0

    selected = trials[start_idx : start_idx + max(1, args.count)]
    if not selected:
        raise ValueError(f"No trials at index {start_idx} (total trials: {len(trials)})")

    slurm_job_id = os.environ.get("SLURM_JOB_ID")
    for offset, trial_params in enumerate(selected):
        idx = start_idx + offset
        name = args.run_name
        if name and len(selected) > 1:
            name = f"{name}_trial{idx:03d}"
        elif not name and slurm_job_id:
            name = f"job{slurm_job_id}_trial{idx:03d}"
        run_trial(
            trial_params,
            env_name=args.env,
            trackio_project=args.trackio_project,
            trackio_group=args.trackio_group,
            trackio_dir=args.trackio_dir,
            run_name=name,
            manual_args=manual_args,
            dry_run=args.dry_run,
        )


if __name__ == "__main__":
    main()
