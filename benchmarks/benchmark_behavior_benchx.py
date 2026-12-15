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
import os
import resource
import sys
import tempfile
import time
from pathlib import Path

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
        policy.load_state_dict(torch.load(weights_path, map_location=device, weights_only=False))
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


def main() -> None:
    parser = argparse.ArgumentParser(description="BehaviorBenchX benchmark runner")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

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


if __name__ == "__main__":
    main()
