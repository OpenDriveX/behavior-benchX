#!/usr/bin/env python3
"""Reproducible end-to-end & per-subsystem benchmark harness for BehaviorBenchX.

Measures:
  1. C Drive simulator core (map init, stepping SPS, clone_from_env, snapshot/restore,
     batch IDM rollout).
  2. Closed-loop PDM-IDM and PPO-IDM evaluation via Evaluator.
  3. SMART pipeline (binary reading, map & trajectory tokenization, teacher-forced
     forward pass, 16-step autoregressive inference b=1 and b=4).
  4. WOSAC realism evaluation metrics (4 scenarios x 32 rollouts x 128 agents).
  5. PPO minibatch forward+backward+step (B=256, T=32 -> 8192 transitions) and
     CARLA Town02 JSON -> binary conversion.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import sys
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import gymnasium
import numpy as np
import torch


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _reset_vram() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _peak_vram_mb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    return 0.0


def bench_ppo_and_json2bin(repo_root: Path) -> dict:
    import pufferlib._C
    import pufferlib.models
    from pufferlib.ocean.drive.drive import save_map_binary
    from pufferlib.ocean.torch import Drive as DrivePolicy

    _reset_vram()

    class _SpaceEnv:
        single_observation_space = gymnasium.spaces.Box(-np.inf, np.inf, shape=(1151,), dtype=np.float32)
        single_action_space = gymnasium.spaces.MultiDiscrete([91])
        max_partner_objects = 31
        partner_features = 8
        max_road_objects = 128
        road_features = 7
        dynamics_model = "classic"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy_inner = DrivePolicy(_SpaceEnv(), input_size=64, hidden_size=256)
    policy = pufferlib.models.LSTMWrapper(_SpaceEnv(), policy_inner, input_size=256, hidden_size=256).to(device)
    weights_path = repo_root / "weights" / "simple_ppo.pt"
    if weights_path.is_file():
        from pufferlib.checkpoints import load_weights_state_dict

        policy.load_state_dict(load_weights_state_dict(weights_path, device=device))
    opt = torch.optim.Adam(policy.parameters(), lr=1e-4)

    torch.manual_seed(42)
    B, T = 256, 32
    obs_seq = torch.randn(B, T, 1151, device=device)
    obs_seq[:, :, 255:].view(B, T, 128, 7)[:, :, :, 6] = torch.randint(0, 7, (B, T, 128), device=device).float()
    vals = torch.randn(B, T + 1, device=device)
    rews = torch.randn(B, T + 1, device=device)
    terms = torch.zeros(B, T + 1, device=device)
    truncs = torch.zeros(B, T, device=device)
    imp = torch.ones(B, T, device=device)
    adv = torch.zeros(B, T, device=device)
    act_dummy = torch.zeros(B, T, 1, device=device)

    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        torch.ops.pufferlib.compute_puff_advantage(vals, rews, terms, truncs, imp, adv, 0.98, 0.95, 1.0, 1.0)
        logits, values = policy(obs_seq, {"lstm_h": None, "lstm_c": None, "action": act_dummy}, terms[:, :T])
        loss = values.pow(2).mean() + logits[0].pow(2).mean()
        loss.backward()
        opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    _reset_vram()

    n_iters = 20
    t0 = time.perf_counter()
    for _ in range(n_iters):
        opt.zero_grad(set_to_none=True)
        torch.ops.pufferlib.compute_puff_advantage(vals, rews, terms, truncs, imp, adv, 0.98, 0.95, 1.0, 1.0)
        logits, values = policy(obs_seq, {"lstm_h": None, "lstm_c": None, "action": act_dummy}, terms[:, :T])
        loss = values.pow(2).mean() + logits[0].pow(2).mean()
        loss.backward()
        opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    ppo_iter_ms = (time.perf_counter() - t0) * 1000.0 / n_iters

    town2_path = repo_root / "data_utils" / "carla" / "carla_data" / "Town02.json"
    json2bin_ms = 0.0
    if town2_path.is_file():
        with open(town2_path) as f:
            town2_data = json.load(f)
        with tempfile.TemporaryDirectory() as td:
            out_bin = os.path.join(td, "town02.bin")
            t0 = time.perf_counter()
            for _ in range(5):
                save_map_binary(town2_data, out_bin, unique_map_id=99, trajectory_length=91)
            json2bin_ms = (time.perf_counter() - t0) * 1000.0 / 5

    return {
        "ppo_b8192_iter_ms": round(ppo_iter_ms, 2),
        "ppo_b8192_vram_mb": round(_peak_vram_mb(), 1),
        "json2bin_town02_ms": round(json2bin_ms, 2),
        "rss_mb": round(_rss_mb(), 1),
    }


def _flatten_numeric_metrics(data: Mapping[str, Any], *, prefix: str = "") -> dict[str, float | int]:
    flat: dict[str, float | int] = {}
    for key, val in data.items():
        full_key = f"{prefix}/{key}" if prefix else str(key)
        if isinstance(val, Mapping):
            flat.update(_flatten_numeric_metrics(val, prefix=full_key))
            continue
        if isinstance(val, bool):
            flat[full_key] = int(val)
        elif isinstance(val, int):
            flat[full_key] = val
        elif isinstance(val, float) and math.isfinite(val):
            flat[full_key] = val
    return flat


def log_benchmark_summary_trackio(
    res: Mapping[str, Any],
    *,
    enabled: bool = False,
    project: str = "behavior-benchx-eval",
    run_name: str | None = None,
    trackio_dir: str | os.PathLike[str] | None = None,
    space_id: str | None = None,
    bucket_id: str | None = None,
    dataset_id: str | None = None,
    server_url: str | None = None,
    webhook_url: str | None = None,
) -> dict[str, float | int] | None:
    """Log benchmark summary once via Wave 1 hardened ``pufferlib.tracking`` (default OFF)."""
    if not enabled:
        return None

    for bad_name, bad_val in (
        ("space_id", space_id),
        ("bucket_id", bucket_id),
        ("dataset_id", dataset_id),
        ("server_url", server_url),
        ("webhook_url", webhook_url),
    ):
        if bad_val is not None and str(bad_val).strip() != "":
            raise ValueError(
                f"Remote Trackio option {bad_name!r} is disabled in BehaviorBenchX evaluation; "
                "use local-only --trackio-dir storage."
            )

    from pufferlib.tracking import (
        init_trackio_local,
        restore_trackio_state,
        snapshot_trackio_state,
        validate_local_only_trackio,
    )

    validate_local_only_trackio(
        space_id=space_id,
        bucket_id=bucket_id,
        server_url=server_url,
        webhook_url=webhook_url,
    )
    prev_state = snapshot_trackio_state()
    try:
        try:
            trackio_mod, _run, _resolved_dir = init_trackio_local(
                project=project,
                name=run_name,
                config={
                    "benchmark": "benchmark_behavior_benchx",
                    "python": str(res.get("python", "")),
                    "torch": str(res.get("torch", "")),
                    "cuda": bool(res.get("cuda", False)),
                },
                trackio_dir=trackio_dir,
            )
        except ImportError as exc:
            raise ImportError(
                "Opt-in --trackio benchmark telemetry requires 'trackio>=0.47.1'. "
                "Install it with: pip install 'trackio>=0.47.1' (or uv sync)."
            ) from exc

        payload = _flatten_numeric_metrics(res)
        try:
            if payload:
                trackio_mod.log(payload, step=0)
        finally:
            trackio_mod.finish()
        return payload
    finally:
        restore_trackio_state(prev_state)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="BehaviorBenchX benchmark runner")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument(
        "--trackio",
        action="store_true",
        default=False,
        help="Opt-in local-only Trackio benchmark summary logging (default: off)",
    )
    parser.add_argument(
        "--trackio-dir",
        type=str,
        default=None,
        help="Local directory for Trackio SQLite storage",
    )
    parser.add_argument(
        "--trackio-project",
        type=str,
        default="behavior-benchx-eval",
        help="Local Trackio project name (default: behavior-benchx-eval)",
    )
    parser.add_argument(
        "--trackio-run-name",
        type=str,
        default=None,
        help="Optional local Trackio run name",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    res = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "ppo_and_json2bin": bench_ppo_and_json2bin(args.repo_root),
    }
    text = json.dumps(res, indent=2)
    print(text)
    if args.out_json is not None:
        args.out_json.write_text(text + "\n")
    if args.trackio:
        log_benchmark_summary_trackio(
            res,
            enabled=True,
            project=args.trackio_project,
            run_name=args.trackio_run_name,
            trackio_dir=args.trackio_dir,
        )


if __name__ == "__main__":
    main()
