# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Unit and regression tests for external-model closed-loop evaluation optimizations."""

from __future__ import annotations

import functools
import math
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch
import torch.nn as nn

import pufferlib.pytorch
from pufferlib.evaluation import Evaluator, EvaluatorConfig
from pufferlib.evaluation._wavefront_adapters import scoped_wavefront_torch_threads
from pufferlib.evaluation.collision_classifier import (
    _nearest_lane_heading,
    _position_in_multiple_lanes,
    ego_crossed_lane_divider,
)
from pufferlib.evaluation.uncertainty import PolicyEnsemble
from pufferlib.ocean.benchmark.eval_realism import collect_custom_policy_rollouts
from pufferlib.ocean.benchmark.evaluator import WOSACEvaluator
from pufferlib.ocean.drive import binding
from pufferlib.ocean.drive.drive import Drive, save_map_binary
from pufferlib.planning import BasePlanner, TorchPolicyBatchPlanner
from pufferlib.planning.conditioned_paper import ConditionedPaperConfig, ConditionedPaperPlanner
from pufferlib.planning.policy import PPOConfig, PPOPlanner, WorldModelConfig, WorldModelPlanner
from pufferlib.planning.registry import create_ego_planner, create_traffic_controller


def _assert_metrics_close(a, b, tol: float = 1e-5) -> None:
    """Assert two MapMetrics match across reward, steps, collision, and goal distance (incl. inf)."""
    assert a.map_id == b.map_id
    assert a.num_steps == b.num_steps
    assert a.collision_rate == b.collision_rate
    assert a.at_fault_collision_rate == b.at_fault_collision_rate
    assert a.offroad_rate == b.offroad_rate
    assert abs(a.total_reward - b.total_reward) <= tol
    assert abs(a.mean_speed_mps - b.mean_speed_mps) <= tol
    if math.isinf(a.final_goal_distance) or math.isinf(b.final_goal_distance):
        assert math.isinf(a.final_goal_distance) and math.isinf(b.final_goal_distance)
    else:
        assert abs(a.final_goal_distance - b.final_goal_distance) <= tol


def _make_map(
    mid: int,
    *,
    n_agents: int = 8,
    n_lanes: int = 12,
    traj_len: int = 40,
    spacing: float = 12.0,
    speed: float = 6.0,
    ego_y: float = 0.0,
    collision_setup: str | None = None,
) -> dict:
    """Create a deterministic synthetic map with configurable agents and lanes."""
    objs = []
    for a in range(n_agents):
        if a == 0:
            x0, y0, vx, vy, h = 20.0, ego_y, speed, 0.0, 0.0
            if collision_setup == "front":
                x0, y0, vx, vy, h = 20.0, 0.0, 8.0, 0.0, 0.0
            elif collision_setup == "stopped":
                x0, y0, vx, vy, h = 20.0, 0.0, 0.0, 0.0, 0.0
            elif collision_setup == "lateral_drift":
                x0, y0, vx, vy, h = 20.0, 0.0, 5.0, 0.8, 0.15
        else:
            lane = a % 3
            x0 = 20.0 + ((a + 1) // 2) * spacing
            y0 = (lane - 1) * 3.7
            vx, vy, h = speed * (0.8 + 0.05 * (a % 4)), 0.0, 0.0
            if a == 1 and collision_setup == "front":
                x0, y0, vx, vy, h = 25.0, 0.0, 0.0, 0.0, 0.0
            elif a == 1 and collision_setup == "stopped":
                x0, y0, vx, vy, h = 14.0, 0.0, 8.0, 0.0, 0.0
            elif a == 1 and collision_setup == "lateral_drift":
                x0, y0, vx, vy, h = 22.0, 2.5, 5.0, -0.8, -0.15
        objs.append(
            {
                "id": a + 1,
                "type": "vehicle",
                "position": [
                    {"x": x0 + vx * 0.1 * t, "y": y0 + vy * 0.1 * t, "z": 0.0}
                    for t in range(traj_len)
                ],
                "velocity": [{"x": vx, "y": vy, "z": 0.0} for _ in range(traj_len)],
                "heading": [h] * traj_len,
                "valid": [1] * traj_len,
                "width": 2.0,
                "length": 4.5,
                "height": 1.5,
                "goalPosition": {"x": x0 + max(vx, 4.0) * 0.1 * (traj_len - 1), "y": y0, "z": 0.0},
                "mark_as_expert": False,
            }
        )

    roads = []
    rid = 100
    for lane_i in range(n_lanes):
        yl = (lane_i - n_lanes // 2) * 3.7
        roads.append(
            {
                "id": rid,
                "type": "lane",
                "geometry": [{"x": float(k) * 8.0, "y": yl, "z": 0.0} for k in range(20)],
                "exit_lanes": [],
            }
        )
        rid += 1
    for side in (-1.0, 1.0):
        roads.append(
            {
                "id": rid,
                "type": "road_edge",
                "geometry": [{"x": float(k) * 8.0, "y": side * (n_lanes * 2.0 + 4.0), "z": 0.0} for k in range(20)],
                "exit_lanes": [],
            }
        )
        rid += 1
    return {"objects": objs, "roads": roads}


def _write_split(tmp_path: Path, maps: list[dict], split: str = "validation") -> Path:
    sdir = tmp_path / split
    sdir.mkdir(parents=True, exist_ok=True)
    for i, m in enumerate(maps):
        save_map_binary(m, str(sdir / f"map_{i:06d}.bin"), unique_map_id=i)
    return tmp_path


class _TinyMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 2, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, out_dim),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _TinyGRUCellPolicy(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 24):
        super().__init__()
        self.enc = nn.Linear(in_dim, hidden)
        self.gru = nn.GRUCell(hidden, hidden)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x: torch.Tensor, h: torch.Tensor):
        h_next = self.gru(torch.tanh(self.enc(x)), h)
        return torch.tanh(self.head(h_next)), h_next


class _TinyLSTMPolicy(nn.Module):
    """Standard PyTorch nn.LSTM with batch_first=False -> state shape (num_layers, B, H)."""

    def __init__(self, in_dim: int, hidden: int = 24, num_layers: int = 2):
        super().__init__()
        self.enc = nn.Linear(in_dim, hidden)
        self.lstm = nn.LSTM(hidden, hidden, num_layers=num_layers, batch_first=False)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x: torch.Tensor, hc: tuple[torch.Tensor, torch.Tensor]):
        z = torch.tanh(self.enc(x)).unsqueeze(0)  # (1, B, H)
        out, next_hc = self.lstm(z, hc)
        return torch.tanh(self.head(out.squeeze(0))), next_hc


class _CustomBatchObsPlanner(BasePlanner):
    def __init__(self, model: nn.Module, *, batch_capable: bool = True, discrete: bool = False):
        super().__init__(
            horizon=1,
            action_dim=2,
            action_lb=np.array([-1.0, -1.0], dtype=np.float32),
            action_ub=np.array([1.0, 1.0], dtype=np.float32),
        )
        self.model = model
        self.supports_batch_obs = batch_capable
        self.discrete = discrete

    @property
    def population_size(self) -> int:
        return 1

    def plot(self, ax, state, axis_limits=None):
        pass

    def plan(self, current_step=0, obs=None, extract_trajectories=False):
        single = obs.ndim == 1
        x = torch.from_numpy(np.ascontiguousarray(np.atleast_2d(obs), dtype=np.float32))
        with torch.inference_mode():
            y = self.model(x)
            if self.discrete:
                idx = torch.argmax(y, dim=-1).numpy().astype(np.int32)
                return int(idx[0]) if single else idx
            arr = y.numpy().astype(np.float32)
            return arr[0] if single else arr


# ---------------------------------------------------------------------------
# 1. Ego-only compute_observations C fast path (0-ULP bit-exact parity)
# ---------------------------------------------------------------------------


def test_ego_only_compute_observations_bitexact_vs_full(tmp_path: Path):
    """Ego-only compute_observations matches full observation pass bit-for-bit across >31 actors."""
    # 44 actors: many within 50m, many beyond 50m (> max_partner_objects=31)
    objs = []
    rng = np.random.default_rng(2026)
    for a in range(44):
        if a < 25:
            x0 = 20.0 + float(rng.uniform(-40.0, 40.0))
            y0 = float(rng.uniform(-35.0, 35.0))
        else:
            # Beyond 50m radius -> should be filtered out by dist_sq <= 2500.0f
            x0 = 20.0 + float(rng.uniform(55.0, 150.0)) * (1.0 if a % 2 == 0 else -1.0)
            y0 = float(rng.uniform(-80.0, 80.0))
        vx = float(rng.uniform(2.0, 10.0))
        objs.append(
            {
                "id": a + 1,
                "type": "vehicle",
                "position": [{"x": x0 + vx * 0.1 * t, "y": y0, "z": 0.0} for t in range(35)],
                "velocity": [{"x": vx, "y": 0.0, "z": 0.0} for _ in range(35)],
                "heading": [0.0] * 35,
                "valid": [1] * 35,
                "width": 2.0,
                "length": 4.5,
                "height": 1.5,
                "goalPosition": {"x": x0 + vx * 3.0, "y": y0, "z": 0.0},
                "mark_as_expert": False,
            }
        )
    m = _make_map(0, n_agents=1, n_lanes=10, traj_len=35)
    m["objects"] = objs
    root = _write_split(tmp_path, [m])

    env_full = Drive(
        data_root=str(root),
        split="validation",
        num_maps=1,
        map_id=0,
        use_all_maps=False,
        action_type="continuous",
        dynamics_model="classic",
        control_mode="control_evaluation",
        episode_length=35,
        num_agents=64,
    )
    env_ego = Drive(
        data_root=str(root),
        split="validation",
        num_maps=1,
        map_id=0,
        use_all_maps=False,
        action_type="continuous",
        dynamics_model="classic",
        control_mode="control_evaluation",
        episode_length=35,
        num_agents=64,
    )
    try:
        for target_idx in (0, 5, env_full.num_agents - 1):
            env_full.reset()
            env_ego.reset()
            binding.vec_set_obs_ego_only(env_full.c_envs, -1)
            binding.vec_set_obs_ego_only(env_ego.c_envs, int(target_idx))
            binding.vec_compute_observations(env_full.c_envs)
            binding.vec_compute_observations(env_ego.c_envs)
            assert np.array_equal(env_ego.observations[target_idx], env_full.observations[target_idx])

            act = np.zeros((env_full.num_agents, 2), dtype=np.float32)
            act[:, 0] = 0.15
            act[target_idx, 1] = 0.05
            for _ in range(20):
                env_full.step(act)
                env_ego.step(act)
                assert np.array_equal(env_ego.observations[target_idx], env_full.observations[target_idx])
    finally:
        env_full.close()
        env_ego.close()


# ---------------------------------------------------------------------------
# 2. Exact FP64 C lane divider & nearest lane heading parity + edge cases
# ---------------------------------------------------------------------------


def _ref_nearest_lane_heading(x: float, y: float, entities: list) -> float | None:
    best_dist_sq = float("inf")
    best_heading = None
    for ent in entities:
        if ent.get("type") != 4:
            continue
        tx = ent.get("traj_x", [])
        ty = ent.get("traj_y", [])
        n = min(len(tx), len(ty))
        if n < 2:
            continue
        for i in range(n - 1):
            ax, ay = float(tx[i]), float(ty[i])
            bx, by = float(tx[i + 1]), float(ty[i + 1])
            abx, aby = bx - ax, by - ay
            ab_sq = abx * abx + aby * aby
            if ab_sq < 1e-12:
                continue
            t = max(0.0, min(1.0, ((x - ax) * abx + (y - ay) * aby) / ab_sq))
            dx = x - (ax + t * abx)
            dy = y - (ay + t * aby)
            d_sq = dx * dx + dy * dy
            if d_sq < best_dist_sq:
                best_dist_sq = d_sq
                best_heading = math.atan2(aby, abx)
    return best_heading


def _ref_ego_crossed(positions: list[tuple[float, float]], ego_width: float, entities: list, lhw: float = 1.75) -> bool:
    if not positions:
        return False
    lanes = []
    for ent in entities:
        if ent.get("type") == 4:
            tx, ty = ent.get("traj_x", []), ent.get("traj_y", [])
            if len(tx) >= 2 and len(ty) >= 2:
                lanes.append((tx, ty))
    if len(lanes) < 2:
        return False
    return any(_position_in_multiple_lanes(x, y, ego_width, lanes, lhw) for x, y in positions)


def test_c_lane_divider_and_nearest_heading_parity_and_edge_cases(tmp_path: Path):
    """C check_ego_crossed_lane_divider and nearest_lane_heading match FP64 Python reference on all types & edge cases."""
    root = _write_split(tmp_path, [_make_map(0, n_agents=6, n_lanes=18, traj_len=25)])
    env = Drive(
        data_root=str(root),
        split="validation",
        num_maps=1,
        map_id=0,
        use_all_maps=False,
        action_type="continuous",
        dynamics_model="classic",
        control_mode="control_evaluation",
        episode_length=25,
        num_agents=32,
    )
    try:
        env.reset()
        c_lanes = binding.vec_get_road_lanes(env.c_envs, 0)
        py_lanes_list = [
            {"type": e["type"], "traj_x": list(e["traj_x"]), "traj_y": list(e["traj_y"])}
            for e in c_lanes
        ]
        np_f32_lanes = [
            {
                "type": 4.0,  # float 4.0 must match int 4
                "traj_x": np.asarray(e["traj_x"], dtype=np.float32),
                "traj_y": np.asarray(e["traj_y"], dtype=np.float32),
            }
            for e in py_lanes_list
        ]
        np_f64_lanes = [
            {
                "type": 4,
                "traj_x": np.asarray(e["traj_x"], dtype=np.float64),
                "traj_y": np.asarray(e["traj_y"], dtype=np.float64),
            }
            for e in py_lanes_list
        ]
        # Mutated BbxEntityList (should disable MapAsset shortcut and inspect Python items)
        mutated_c_lanes = binding.vec_get_road_lanes(env.c_envs, 0)
        mutated_c_lanes[0] = {"type": 4, "traj_x": [0.0, 100.0], "traj_y": [1000.0, 1000.0]}

        queries = [
            [(25.0, 0.0), (26.0, 1.8)],
            [(25.0, 1.85)],  # right between y=0 and y=3.7
            [(25.0, 0.0)],  # single lane center
            [(500.0, 500.0)],  # far outside all lanes
            [(25.0, 1000.0), (25.0, 999.0)],
        ]
        for container in (c_lanes, py_lanes_list, np_f32_lanes, np_f64_lanes, mutated_c_lanes):
            for pts in queries:
                got = ego_crossed_lane_divider(pts, 2.0, container, lane_half_width=1.75)
                ref = _ref_ego_crossed(pts, 2.0, container, lhw=1.75)
                assert got == ref
            for qx, qy in ((25.0, 0.2), (40.0, 3.6), (500.0, 500.0), (50.0, 1000.5)):
                got_h = _nearest_lane_heading(qx, qy, container)
                ref_h = _ref_nearest_lane_heading(qx, qy, container)
                if ref_h is None:
                    assert got_h is None
                else:
                    assert got_h is not None and abs(got_h - ref_h) <= 1e-12
    finally:
        env.close()

    # Pathological edge cases
    assert ego_crossed_lane_divider([], 2.0, []) is False
    assert _nearest_lane_heading(0.0, 0.0, []) is None
    assert _nearest_lane_heading(float("nan"), 0.0, py_lanes_list) is None
    assert _nearest_lane_heading(0.0, float("inf"), py_lanes_list) is None
    assert ego_crossed_lane_divider([(float("nan"), 0.0)], 2.0, py_lanes_list) is False
    assert ego_crossed_lane_divider([(25.0, 1.85)], -10.0, py_lanes_list, lane_half_width=1.0) is False

    tricky_entities = [
        {"type": 5, "traj_x": [0.0, 10.0], "traj_y": [0.0, 0.0]},  # wrong type
        {"type": 4, "traj_x": [0.0], "traj_y": [0.0]},  # < 2 points
        {"type": 4, "traj_x": [1.0, 1.0], "traj_y": [1.0, 1.0]},  # zero-length segment
        {"type": 4, "traj_x": [float("nan"), 5.0], "traj_y": [0.0, 0.0]},  # NaN endpoint
        {"type": 4, "traj_x": [0.0, 10.0, 20.0], "traj_y": [0.0, 0.0]},  # mismatched lengths
        {"type": 4, "traj_x": [0.0, 10.0], "traj_y": [1.0, 1.0]},
    ]
    assert ego_crossed_lane_divider([(5.0, 0.5)], 2.0, tricky_entities) == _ref_ego_crossed(
        [(5.0, 0.5)], 2.0, tricky_entities
    )
    h_got = _nearest_lane_heading(5.0, 0.4, tricky_entities)
    h_ref = _ref_nearest_lane_heading(5.0, 0.4, tricky_entities)
    assert h_got is not None and h_ref is not None and abs(h_got - h_ref) <= 1e-12


# ---------------------------------------------------------------------------
# 3. Lazy collision lane loading parity (C + Python)
# ---------------------------------------------------------------------------


def test_lazy_collision_lane_loading_skips_unambiguous_and_matches_eager(tmp_path: Path):
    """Unambiguous collisions skip entities_loader; lateral+drift invokes it and matches eager."""
    ego_front = {"x": 10.0, "y": 0.0, "vx": 8.0, "vy": 0.0, "heading": 0.0, "width": 2.0, "length": 4.5, "type": 1}
    other_front = {"x": 14.0, "y": 0.0, "vx": 1.0, "vy": 0.0, "heading": 0.0, "width": 2.0, "length": 4.5, "type": 1}

    loader_calls = [0]

    def _loader():
        loader_calls[0] += 1
        return [
            {"type": 4, "traj_x": [0.0, 40.0], "traj_y": [0.0, 0.0]},
            {"type": 4, "traj_x": [0.0, 40.0], "traj_y": [3.5, 3.5]},
        ]

    snaps_lazy: list = []
    snaps_eager: list = []
    hist_straight = [(float(k), 0.0) for k in range(11)]
    c1, f1 = Evaluator._record_collision_snapshot(
        snaps_lazy, 0, 5, ego_front, other_front, None, hist_straight, entities_loader=_loader
    )
    c2, f2 = Evaluator._record_collision_snapshot(
        snaps_eager, 0, 5, ego_front, other_front, _loader(), hist_straight
    )
    assert (c1, f1) == (c2, f2)
    assert loader_calls[0] == 1  # only eager call ran; lazy skipped loader!

    # Lateral collision WITH drift crossing divider -> loader MUST be invoked and match eager
    loader_calls[0] = 0
    ego_lat = {"x": 10.0, "y": 1.75, "vx": 5.0, "vy": 0.0, "heading": 0.0, "width": 2.0, "length": 4.5, "type": 1}
    other_lat = {"x": 10.2, "y": 3.8, "vx": 5.0, "vy": 0.0, "heading": 0.0, "width": 2.0, "length": 4.5, "type": 1}
    hist_drift = [(float(k), 0.2 * k) for k in range(11)]
    c3, f3 = Evaluator._record_collision_snapshot(
        snaps_lazy, 0, 5, ego_lat, other_lat, None, hist_drift, entities_loader=_loader
    )
    assert loader_calls[0] == 1
    c4, f4 = Evaluator._record_collision_snapshot(
        snaps_eager, 0, 5, ego_lat, other_lat, _loader(), hist_drift
    )
    assert (c3, f3) == (c4, f4) and f3 is True

    # End-to-end C wavefront vs sequential parity across front, stopped, and lateral_drift maps
    maps = [
        _make_map(0, n_agents=4, n_lanes=8, traj_len=30, collision_setup="front"),
        _make_map(1, n_agents=4, n_lanes=8, traj_len=30, collision_setup="stopped"),
        _make_map(2, n_agents=4, n_lanes=8, traj_len=30, collision_setup="lateral_drift"),
    ]
    root = _write_split(tmp_path, maps)
    idm_cfg = {"eval": {"episode_length": 30}, "traffic": {"type": "idm", "idm": {"target_velocity": 10.0}}}
    cv_cfg = {"eval": {"episode_length": 30}, "planner": {"type": "constant_velocity", "constant_velocity": {}}}
    with mock.patch.dict("os.environ", {"DRIVE_BINARIES_DATA_ROOT": str(root)}):
        ev_seq = Evaluator(
            EvaluatorConfig(split="validation", num_maps=3, episode_length=30, num_workers=1, batch_size=1, output_dir=str(tmp_path / "c_seq")),
            functools.partial(create_ego_planner, cv_cfg),
            functools.partial(create_traffic_controller, idm_cfg),
        )
        ev_seq.run([0, 1, 2])
        ev_bat = Evaluator(
            EvaluatorConfig(split="validation", num_maps=3, episode_length=30, num_workers=2, batch_size=3, output_dir=str(tmp_path / "c_bat")),
            functools.partial(create_ego_planner, cv_cfg),
            functools.partial(create_traffic_controller, idm_cfg),
        )
        ev_bat.run([0, 1, 2])
    for a, b in zip(ev_seq.all_metrics, ev_bat.all_metrics):
        _assert_metrics_close(a, b, tol=1e-6)


# ---------------------------------------------------------------------------
# 4. Parallel vec_get_batch_roadgraphs parity
# ---------------------------------------------------------------------------


def test_parallel_vec_get_batch_roadgraphs_bitexact(tmp_path: Path):
    """Multi-worker vec_get_batch_roadgraphs matches single-worker output bit-for-bit."""
    maps = [_make_map(i, n_agents=4, n_lanes=30, traj_len=20) for i in range(8)]
    root = _write_split(tmp_path, maps)

    env1 = Drive(
        data_root=str(root),
        split="validation",
        num_maps=8,
        use_all_maps=True,
        num_workers=1,
        action_type="continuous",
        dynamics_model="classic",
        control_mode="control_evaluation",
        episode_length=20,
        num_agents=8 * 4,
    )
    env8 = Drive(
        data_root=str(root),
        split="validation",
        num_maps=8,
        use_all_maps=True,
        num_workers=4,
        action_type="continuous",
        dynamics_model="classic",
        control_mode="control_evaluation",
        episode_length=20,
        num_agents=8 * 4,
    )
    try:
        env1.reset()
        env8.reset()
        rg1 = binding.vec_get_batch_roadgraphs(env1.c_envs)
        rg8 = binding.vec_get_batch_roadgraphs(env8.c_envs)
        assert len(rg1) == len(rg8)
        for arr1, arr8 in zip(rg1, rg8):
            assert np.array_equal(arr1, arr8)
    finally:
        env1.close()
        env8.close()


# ---------------------------------------------------------------------------
# 5. Registry neural planners: shared cache, <100-map split, wavefront parity
# ---------------------------------------------------------------------------


def test_registry_neural_planners_shared_cache_and_wavefront_parity(tmp_path: Path, monkeypatch):
    """PPO, WorldModel, ConditionedPaper (jerk & mixed classic), and ClassicObsView match batch_size=1."""
    maps = [_make_map(i, n_agents=6, n_lanes=10, traj_len=25, spacing=10.0 + i) for i in range(4)]
    root = _write_split(tmp_path, maps)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(root))

    # Build checkpoints
    env_c = Drive(
        data_root=str(root), split="validation", num_maps=1, map_id=0, use_all_maps=False,
        action_type="continuous", dynamics_model="classic", control_mode="control_evaluation",
        episode_length=25, num_agents=32,
    )
    torch.manual_seed(11)
    ppo = PPOPlanner(env_c, 0, np.array([-1.0, -1.0]), np.array([1.0, 1.0]), PPOConfig(device="cpu", weights_path=""))
    ppo_ckpt = str(tmp_path / "ppo.pt")
    torch.save({"model_state_dict": ppo.policy.state_dict()}, ppo_ckpt)

    wm = WorldModelPlanner(env_c, 0, np.array([-1.0, -1.0]), np.array([1.0, 1.0]), WorldModelConfig(device="cpu", weights_path=""))
    wm_ckpt = str(tmp_path / "wm.pt")
    torch.save({"model_state_dict": wm.policy.state_dict()}, wm_ckpt)
    env_c.close()

    env_j = Drive(
        data_root=str(root), split="validation", num_maps=1, map_id=0, use_all_maps=False,
        action_type="continuous", dynamics_model="jerk", reward_conditioning=True,
        creward_deterministic=True, control_mode="control_evaluation",
        episode_length=25, num_agents=32,
    )
    cp = ConditionedPaperPlanner(
        env_j, 0, np.array([-1.0, -1.0]), np.array([1.0, 1.0]),
        ConditionedPaperConfig(device="cpu", weights_path=""),
    )
    cp_ckpt = str(tmp_path / "cp.pt")
    torch.save({"model_state_dict": cp.policy.state_dict()}, cp_ckpt)
    env_j.close()

    idm_cfg = {"eval": {"episode_length": 25}, "traffic": {"type": "idm", "idm": {"target_velocity": 12.0}}}
    other_idm = functools.partial(create_traffic_controller, idm_cfg)
    ego_map = {0: 0, 1: 1, 2: 2, 3: 0}

    # 5a. PPOPlanner (continuous vs seq, discrete adapter vs per-slot wavefront) + single ckpt load!
    ppo_cfg = {"eval": {"episode_length": 25}, "planner": {"type": "ppo", "ppo": {"weights_path": ppo_ckpt, "device": "cpu"}}}
    from pufferlib import checkpoints as ckpt_mod
    from pufferlib.evaluation import _wavefront_adapters as wf_mod

    orig_load = ckpt_mod.load_weights_state_dict
    load_count = [0]

    def _counting_load(*args, **kwargs):
        load_count[0] += 1
        return orig_load(*args, **kwargs)

    ev_seq = Evaluator(
        EvaluatorConfig(split="validation", num_maps=4, episode_length=25, action_type="continuous", num_workers=1, batch_size=1, output_dir=str(tmp_path / "ppo_s_cont")),
        functools.partial(create_ego_planner, ppo_cfg),
        other_idm,
    )
    load_count[0] = 0
    with mock.patch.object(ckpt_mod, "load_weights_state_dict", side_effect=_counting_load):
        ev_seq.run([0, 1, 2, 3], ego_agent_indices=ego_map)
    assert load_count[0] == 1  # shared cache reused across all 4 sequential maps!

    ev_wf = Evaluator(
        EvaluatorConfig(split="validation", num_maps=4, episode_length=25, action_type="continuous", num_workers=1, batch_size=2, output_dir=str(tmp_path / "ppo_w_cont")),
        functools.partial(create_ego_planner, ppo_cfg),
        other_idm,
    )
    load_count[0] = 0
    with mock.patch.object(ckpt_mod, "load_weights_state_dict", side_effect=_counting_load):
        ev_wf.run([0, 1, 2, 3], ego_agent_indices=ego_map)
    assert load_count[0] == 1  # shared cache reused across 2 chunks x 2 maps!

    assert len(ev_seq.all_metrics) == 4 and len(ev_wf.all_metrics) == 4
    for a, b in zip(ev_seq.all_metrics, ev_wf.all_metrics):
        _assert_metrics_close(a, b, tol=1e-5)

    # Discrete wavefront: WavefrontEgoPolicyAdapter vs per-slot wavefront
    ev_wd_ref = Evaluator(
        EvaluatorConfig(split="validation", num_maps=4, episode_length=25, action_type="discrete", num_workers=1, batch_size=4, output_dir=str(tmp_path / "ppo_wd_ref")),
        functools.partial(create_ego_planner, ppo_cfg),
        other_idm,
    )
    with mock.patch.object(wf_mod.WavefrontEgoPolicyAdapter, "try_create", return_value=None):
        ev_wd_ref.run([0, 1, 2, 3], ego_agent_indices=ego_map)
    ev_wd_opt = Evaluator(
        EvaluatorConfig(split="validation", num_maps=4, episode_length=25, action_type="discrete", num_workers=1, batch_size=4, output_dir=str(tmp_path / "ppo_wd_opt")),
        functools.partial(create_ego_planner, ppo_cfg),
        other_idm,
    )
    ev_wd_opt.run([0, 1, 2, 3], ego_agent_indices=ego_map)
    assert len(ev_wd_ref.all_metrics) == 4 and len(ev_wd_opt.all_metrics) == 4
    for a, b in zip(ev_wd_ref.all_metrics, ev_wd_opt.all_metrics):
        _assert_metrics_close(a, b, tol=1e-5)

    # 5b. Empty weights_path must NOT share random weights across maps
    ppo_rand_cfg = {"eval": {"episode_length": 25}, "planner": {"type": "ppo", "ppo": {"weights_path": "", "device": "cpu"}}}
    ev_rand = Evaluator(
        EvaluatorConfig(split="validation", num_maps=2, episode_length=25, num_workers=1, batch_size=1, output_dir=str(tmp_path / "ppo_rand")),
        functools.partial(create_ego_planner, ppo_rand_cfg),
        other_idm,
    )
    ev_rand.run([0, 1])
    assert ev_rand._shared_registry_ego is None

    # 5c. WorldModelPlanner wavefront parity
    wm_cfg = {"eval": {"episode_length": 25}, "planner": {"type": "world_model", "world_model": {"weights_path": wm_ckpt, "device": "cpu"}}}
    ev_wm_s = Evaluator(
        EvaluatorConfig(split="validation", num_maps=4, episode_length=25, num_workers=1, batch_size=1, output_dir=str(tmp_path / "wm_s")),
        functools.partial(create_ego_planner, wm_cfg), other_idm,
    )
    ev_wm_w = Evaluator(
        EvaluatorConfig(split="validation", num_maps=4, episode_length=25, num_workers=1, batch_size=4, output_dir=str(tmp_path / "wm_w")),
        functools.partial(create_ego_planner, wm_cfg), other_idm,
    )
    ev_wm_s.run([0, 1, 2, 3])
    ev_wm_w.run([0, 1, 2, 3])
    for a, b in zip(ev_wm_s.all_metrics, ev_wm_w.all_metrics):
        _assert_metrics_close(a, b, tol=1e-5)

    # 5d. ConditionedPaperPlanner (jerk mode AND classic mixed-env mode on 4-map split!)
    cp_cfg = {"eval": {"episode_length": 25}, "planner": {"type": "conditioned_paper", "conditioned_paper": {"weights_path": cp_ckpt, "device": "cpu"}}}
    for dyn_mode, overrides in (
        ("jerk", {}),
        ("classic", {"emit_jerk_ego_obs": True}),
    ):
        ev_cp_s = Evaluator(
            EvaluatorConfig(
                split="validation", num_maps=4, episode_length=25, dynamics_model=dyn_mode,
                reward_conditioning=True, creward_deterministic=True, env_reward_overrides=overrides,
                num_workers=1, batch_size=1, output_dir=str(tmp_path / f"cp_s_{dyn_mode}"),
            ),
            functools.partial(create_ego_planner, cp_cfg), other_idm,
        )
        ev_cp_w = Evaluator(
            EvaluatorConfig(
                split="validation", num_maps=4, episode_length=25, dynamics_model=dyn_mode,
                reward_conditioning=True, creward_deterministic=True, env_reward_overrides=overrides,
                num_workers=1, batch_size=4, output_dir=str(tmp_path / f"cp_w_{dyn_mode}"),
            ),
            functools.partial(create_ego_planner, cp_cfg), other_idm,
        )
        ev_cp_s.run([0, 1, 2, 3])
        ev_cp_w.run([0, 1, 2, 3])
        assert len(ev_cp_s.all_metrics) == 4 and len(ev_cp_w.all_metrics) == 4
        for a, b in zip(ev_cp_s.all_metrics, ev_cp_w.all_metrics):
            _assert_metrics_close(a, b, tol=1e-5)

    # 5e. Misconfigured ConditionedPaperPlanner (wrong obs layout) degrades cleanly without crashing wavefront
    ev_cp_bad = Evaluator(
        EvaluatorConfig(
            split="validation", num_maps=2, episode_length=10, dynamics_model="classic",
            reward_conditioning=False, num_workers=1, batch_size=2, output_dir=str(tmp_path / "cp_bad"),
        ),
        functools.partial(create_ego_planner, cp_cfg), other_idm,
    )
    ev_cp_bad.run([0, 1])
    assert len(ev_cp_bad.all_metrics) == 0

    # 5f. ClassicObsView-wrapped PPOPlanner in mixed-env mode
    ev_cov_s = Evaluator(
        EvaluatorConfig(
            split="validation", num_maps=4, episode_length=25, dynamics_model="classic",
            reward_conditioning=True, creward_deterministic=True,
            env_reward_overrides={"emit_jerk_ego_obs": True},
            num_workers=1, batch_size=1, output_dir=str(tmp_path / "cov_s"),
        ),
        functools.partial(create_ego_planner, ppo_cfg), other_idm,
    )
    ev_cov_w = Evaluator(
        EvaluatorConfig(
            split="validation", num_maps=4, episode_length=25, dynamics_model="classic",
            reward_conditioning=True, creward_deterministic=True,
            env_reward_overrides={"emit_jerk_ego_obs": True},
            num_workers=1, batch_size=4, output_dir=str(tmp_path / "cov_w"),
        ),
        functools.partial(create_ego_planner, ppo_cfg), other_idm,
    )
    ev_cov_s.run([0, 1, 2, 3])
    ev_cov_w.run([0, 1, 2, 3])
    assert len(ev_cov_s.all_metrics) == 4 and len(ev_cov_w.all_metrics) == 4
    for a, b in zip(ev_cov_s.all_metrics, ev_cov_w.all_metrics):
        _assert_metrics_close(a, b, tol=1e-5)


# ---------------------------------------------------------------------------
# 6. Custom BasePlanner (supports_batch_obs=True) & step-0 graceful fallback
# ---------------------------------------------------------------------------


def test_wavefront_custom_batch_obs_parity_and_step0_fallback(tmp_path: Path, monkeypatch):
    """Custom BasePlanner(supports_batch_obs=True) matches seq; invalid step-0 batch falls back cleanly."""
    maps = [
        _make_map(0, n_agents=1, n_lanes=8, traj_len=25),  # solo map
        _make_map(1, n_agents=6, n_lanes=8, traj_len=25, collision_setup="front"),  # early termination
        _make_map(2, n_agents=6, n_lanes=8, traj_len=25),
        _make_map(3, n_agents=6, n_lanes=8, traj_len=25),
    ]
    root = _write_split(tmp_path, maps)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(root))

    env_tmp = Drive(
        data_root=str(root), split="validation", num_maps=1, map_id=0, use_all_maps=False,
        action_type="continuous", dynamics_model="classic", control_mode="control_evaluation",
        episode_length=25, num_agents=32,
    )
    obs_dim = env_tmp.num_obs
    env_tmp.close()

    idm_cfg = {"eval": {"episode_length": 25}, "traffic": {"type": "idm", "idm": {"target_velocity": 12.0}}}
    other_idm = functools.partial(create_traffic_controller, idm_cfg)

    torch.manual_seed(99)
    mlp_c = _TinyMLP(obs_dim, out_dim=2).eval()
    mlp_d = _TinyMLP(obs_dim, out_dim=91).eval()

    ev_s = Evaluator(
        EvaluatorConfig(split="validation", num_maps=4, episode_length=25, action_type="continuous", num_workers=1, batch_size=1, output_dir=str(tmp_path / "cb_s_cont")),
        lambda env, ac, op, ei: _CustomBatchObsPlanner(mlp_c, batch_capable=True, discrete=False),
        other_idm,
    )
    ev_w = Evaluator(
        EvaluatorConfig(split="validation", num_maps=4, episode_length=25, action_type="continuous", num_workers=1, batch_size=4, output_dir=str(tmp_path / "cb_w_cont")),
        lambda env, ac, op, ei: _CustomBatchObsPlanner(mlp_c, batch_capable=True, discrete=False),
        other_idm,
    )
    ev_s.run([0, 1, 2, 3], ego_agent_indices={0: 0, 1: 0, 2: 2, 3: 3})
    ev_w.run([0, 1, 2, 3], ego_agent_indices={0: 0, 1: 0, 2: 2, 3: 3})
    assert len(ev_s.all_metrics) == 4 and len(ev_w.all_metrics) == 4
    for a, b in zip(ev_s.all_metrics, ev_w.all_metrics):
        _assert_metrics_close(a, b, tol=1e-5)

    # Discrete custom supports_batch_obs=True vs unbatched wavefront (batch_capable=False)
    ev_ds = Evaluator(
        EvaluatorConfig(split="validation", num_maps=4, episode_length=25, action_type="discrete", num_workers=1, batch_size=4, output_dir=str(tmp_path / "cb_s_disc")),
        lambda env, ac, op, ei: _CustomBatchObsPlanner(mlp_d, batch_capable=False, discrete=True),
        other_idm,
    )
    ev_dw = Evaluator(
        EvaluatorConfig(split="validation", num_maps=4, episode_length=25, action_type="discrete", num_workers=1, batch_size=4, output_dir=str(tmp_path / "cb_w_disc")),
        lambda env, ac, op, ei: _CustomBatchObsPlanner(mlp_d, batch_capable=True, discrete=True),
        other_idm,
    )
    ev_ds.run([0, 1, 2, 3], ego_agent_indices={0: 0, 1: 0, 2: 2, 3: 3})
    ev_dw.run([0, 1, 2, 3], ego_agent_indices={0: 0, 1: 0, 2: 2, 3: 3})
    assert len(ev_ds.all_metrics) == 4 and len(ev_dw.all_metrics) == 4
    for a, b in zip(ev_ds.all_metrics, ev_dw.all_metrics):
        _assert_metrics_close(a, b, tol=1e-5)

    # Step-0 fallback when a planner advertises supports_batch_obs=True but rejects 2D input
    class _Rejects2DPlanner(BasePlanner):
        supports_batch_obs = True

        def __init__(self):
            super().__init__(horizon=1, action_dim=2, action_lb=np.array([-1.0, -1.0]), action_ub=np.array([1.0, 1.0]))

        @property
        def population_size(self) -> int:
            return 1

        def plot(self, ax, state, axis_limits=None):
            pass

        def plan(self, current_step=0, obs=None, extract_trajectories=False):
            if obs.ndim != 1:
                raise ValueError("only 1D obs accepted")
            return np.array([0.2, 0.0], dtype=np.float32)

    ev_fb_s = Evaluator(
        EvaluatorConfig(split="validation", num_maps=4, episode_length=20, num_workers=1, batch_size=1, output_dir=str(tmp_path / "fb_s")),
        lambda env, ac, op, ei: _Rejects2DPlanner(), other_idm,
    )
    ev_fb_w = Evaluator(
        EvaluatorConfig(split="validation", num_maps=4, episode_length=20, num_workers=1, batch_size=4, output_dir=str(tmp_path / "fb_w")),
        lambda env, ac, op, ei: _Rejects2DPlanner(), other_idm,
    )
    ev_fb_s.run([0, 1, 2, 3])
    ev_fb_w.run([0, 1, 2, 3])
    assert len(ev_fb_w.all_metrics) == 4
    for a, b in zip(ev_fb_s.all_metrics, ev_fb_w.all_metrics):
        _assert_metrics_close(a, b, tol=1e-6)


# ---------------------------------------------------------------------------
# 7. WavefrontTrafficPolicyAdapter parity & fallback
# ---------------------------------------------------------------------------


def test_wavefront_traffic_policy_adapter_parity_and_fallback(tmp_path: Path, monkeypatch):
    """Built-in PPO traffic and custom shared/batch-obs neural traffic match seq (with solo maps & fallback)."""
    maps = [
        _make_map(0, n_agents=1, n_lanes=8, traj_len=25),  # solo agent map
        _make_map(1, n_agents=5, n_lanes=8, traj_len=25),
        _make_map(2, n_agents=7, n_lanes=8, traj_len=25),
        _make_map(3, n_agents=4, n_lanes=8, traj_len=25),
    ]
    root = _write_split(tmp_path, maps)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(root))

    env_tmp = Drive(
        data_root=str(root), split="validation", num_maps=1, map_id=1, use_all_maps=False,
        action_type="continuous", dynamics_model="classic", control_mode="control_evaluation",
        episode_length=25, num_agents=32,
    )
    obs_dim = env_tmp.num_obs
    ppo = PPOPlanner(env_tmp, 0, np.array([-1.0, -1.0]), np.array([1.0, 1.0]), PPOConfig(device="cpu", weights_path=""))
    ppo_ckpt = str(tmp_path / "traf_ppo.pt")
    torch.save({"model_state_dict": ppo.policy.state_dict()}, ppo_ckpt)
    env_tmp.close()

    torch.manual_seed(55)
    ego_mlp = _TinyMLP(obs_dim, 2).eval()
    traf_mlp = _TinyMLP(obs_dim, 2).eval()
    shared_traf = _CustomBatchObsPlanner(traf_mlp, batch_capable=True)
    ego_map = {0: 0, 1: 2, 2: 4, 3: 1}

    # 7a. Built-in PPO traffic controller
    ppo_t_cfg = {"eval": {"episode_length": 25}, "traffic": {"type": "ppo", "ppo": {"weights_path": ppo_ckpt, "device": "cpu"}}}
    ev_pt_s = Evaluator(
        EvaluatorConfig(split="validation", num_maps=4, episode_length=25, num_workers=1, batch_size=1, output_dir=str(tmp_path / "pt_s")),
        lambda env, ac, op, ei: _CustomBatchObsPlanner(ego_mlp, batch_capable=True),
        functools.partial(create_traffic_controller, ppo_t_cfg),
    )
    ev_pt_w = Evaluator(
        EvaluatorConfig(split="validation", num_maps=4, episode_length=25, num_workers=1, batch_size=4, output_dir=str(tmp_path / "pt_w")),
        lambda env, ac, op, ei: _CustomBatchObsPlanner(ego_mlp, batch_capable=True),
        functools.partial(create_traffic_controller, ppo_t_cfg),
    )
    ev_pt_s.run([0, 1, 2, 3], ego_agent_indices=ego_map)
    ev_pt_w.run([0, 1, 2, 3], ego_agent_indices=ego_map)
    for a, b in zip(ev_pt_s.all_metrics, ev_pt_w.all_metrics):
        assert abs(a.final_goal_distance - b.final_goal_distance) <= 1e-5

    # 7b. Shared custom neural traffic controller
    ev_ct_s = Evaluator(
        EvaluatorConfig(split="validation", num_maps=4, episode_length=25, num_workers=1, batch_size=1, output_dir=str(tmp_path / "ct_s")),
        lambda env, ac, op, ei: _CustomBatchObsPlanner(ego_mlp, batch_capable=True),
        lambda env, ac, ei: shared_traf,
    )
    ev_ct_w = Evaluator(
        EvaluatorConfig(split="validation", num_maps=4, episode_length=25, num_workers=1, batch_size=4, output_dir=str(tmp_path / "ct_w")),
        lambda env, ac, op, ei: _CustomBatchObsPlanner(ego_mlp, batch_capable=True),
        lambda env, ac, ei: shared_traf,
    )
    ev_ct_s.run([0, 1, 2, 3], ego_agent_indices=ego_map)
    ev_ct_w.run([0, 1, 2, 3], ego_agent_indices=ego_map)
    for a, b in zip(ev_ct_s.all_metrics, ev_ct_w.all_metrics):
        assert abs(a.final_goal_distance - b.final_goal_distance) <= 1e-5

    # 7c. Opt-in custom traffic that rejects combined batch (>6 agents) falls back on step 0 cleanly
    class _MaxSixTraffic(BasePlanner):
        supports_batch_obs = True

        def __init__(self):
            super().__init__(horizon=1, action_dim=2, action_lb=np.array([-1.0, -1.0]), action_ub=np.array([1.0, 1.0]))

        @property
        def population_size(self) -> int:
            return 1

        def plot(self, ax, state, axis_limits=None):
            pass

        def plan(self, current_step=0, obs=None, extract_trajectories=False):
            if obs.shape[0] > 6:
                raise RuntimeError("too many agents in one call")
            return np.full((obs.shape[0], 2), [0.1, 0.0], dtype=np.float32)

    m6 = _MaxSixTraffic()
    ev_fb_s = Evaluator(
        EvaluatorConfig(split="validation", num_maps=4, episode_length=20, num_workers=1, batch_size=1, output_dir=str(tmp_path / "tfb_s")),
        lambda env, ac, op, ei: _CustomBatchObsPlanner(ego_mlp, batch_capable=False),
        lambda env, ac, ei: m6,
    )
    ev_fb_w = Evaluator(
        EvaluatorConfig(split="validation", num_maps=4, episode_length=20, num_workers=1, batch_size=4, output_dir=str(tmp_path / "tfb_w")),
        lambda env, ac, op, ei: _CustomBatchObsPlanner(ego_mlp, batch_capable=False),
        lambda env, ac, ei: m6,
    )
    ev_fb_s.run([0, 1, 2, 3], ego_agent_indices=ego_map)
    ev_fb_w.run([0, 1, 2, 3], ego_agent_indices=ego_map)
    for a, b in zip(ev_fb_s.all_metrics, ev_fb_w.all_metrics):
        _assert_metrics_close(a, b, tol=1e-6)

    # 7d. Shared custom traffic WITHOUT supports_batch_obs=True must NEVER be cross-map batched
    # (protects stateful controllers that expect per-map agent counts even when one map ends early).
    class _StatefulSharedTraffic(BasePlanner):
        supports_batch_obs = False

        def __init__(self):
            super().__init__(horizon=1, action_dim=2, action_lb=np.array([-1.0, -1.0]), action_ub=np.array([1.0, 1.0]))
            self.seen_sizes = []

        @property
        def population_size(self) -> int:
            return 1

        def plot(self, ax, state, axis_limits=None):
            pass

        def plan(self, current_step=0, obs=None, extract_trajectories=False):
            n = int(obs.shape[0])
            self.seen_sizes.append(n)
            # Combined batch across maps 1+2+3 would be 4+6+3 = 13 > 6
            assert n <= 6, f"Non-opt-in shared traffic was erroneously cross-map batched (n={n})"
            return np.zeros((n, 2), dtype=np.float32)

    st_traf = _StatefulSharedTraffic()
    ev_st_w = Evaluator(
        EvaluatorConfig(split="validation", num_maps=4, episode_length=15, num_workers=1, batch_size=4, output_dir=str(tmp_path / "tst_w")),
        lambda env, ac, op, ei: _CustomBatchObsPlanner(ego_mlp, batch_capable=False),
        lambda env, ac, ei: st_traf,
    )
    ev_st_w.run([0, 1, 2, 3], ego_agent_indices=ego_map)
    assert len(ev_st_w.all_metrics) == 4 and len(st_traf.seen_sizes) > 0


# ---------------------------------------------------------------------------
# 8. TorchPolicyBatchPlanner (MLP, GRU, LSTM state_batch_dim=1, snapshots, CUDA)
# ---------------------------------------------------------------------------


def test_torch_policy_batch_planner_stateless_recurrent_snapshot_and_cuda(tmp_path: Path, monkeypatch):
    """TorchPolicyBatchPlanner matches sequential BasePlanner across MLP, GRU, LSTM, snapshots, and CUDA."""
    maps = [
        _make_map(0, n_agents=5, n_lanes=8, traj_len=25, collision_setup="front"),  # terminates early!
        _make_map(1, n_agents=6, n_lanes=8, traj_len=25),
        _make_map(2, n_agents=4, n_lanes=8, traj_len=25, ego_y=1.0),
        _make_map(3, n_agents=7, n_lanes=8, traj_len=25),
    ]
    root = _write_split(tmp_path, maps)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(root))

    env_tmp = Drive(
        data_root=str(root), split="validation", num_maps=1, map_id=0, use_all_maps=False,
        action_type="continuous", dynamics_model="classic", control_mode="control_evaluation",
        episode_length=25, num_agents=32,
    )
    obs_dim = env_tmp.num_obs
    env_tmp.close()

    idm_cfg = {"eval": {"episode_length": 25}, "traffic": {"type": "idm", "idm": {"target_velocity": 12.0}}}
    other_idm = functools.partial(create_traffic_controller, idm_cfg)

    # 8a. Recurrent GRUCell (state_batch_dim=0) with asynchronous early termination
    torch.manual_seed(17)
    gru = _TinyGRUCellPolicy(obs_dim, hidden=24).eval()

    class _SeqGRU(BasePlanner):
        def __init__(self):
            super().__init__(horizon=1, action_dim=2, action_lb=np.array([-1.0, -1.0]), action_ub=np.array([1.0, 1.0]))
            self.h = None

        @property
        def population_size(self):
            return 1

        def plot(self, ax, state, axis_limits=None):
            pass

        def reset(self):
            self.h = None

        def plan(self, current_step=0, obs=None, extract_trajectories=False):
            if self.h is None:
                self.h = torch.zeros(1, 24)
            with torch.inference_mode():
                y, self.h = gru(torch.from_numpy(np.ascontiguousarray(obs[None, :], dtype=np.float32)), self.h)
            return y[0].numpy()

    ev_gru_s = Evaluator(
        EvaluatorConfig(split="validation", num_maps=4, episode_length=25, num_workers=1, batch_size=1, output_dir=str(tmp_path / "tp_gru_s")),
        lambda env, ac, op, ei: _SeqGRU(), other_idm,
    )
    ev_gru_s.run([0, 1, 2, 3])
    ev_gru_b = Evaluator(
        EvaluatorConfig(split="validation", num_maps=4, episode_length=25, num_workers=1, batch_size=4, output_dir=str(tmp_path / "tp_gru_b")),
        lambda env, ac, op, ei: _SeqGRU(), other_idm,
    )
    bp_gru = TorchPolicyBatchPlanner(gru, device="cpu", init_state_fn=lambda B, d: torch.zeros(B, 24, device=d))
    ev_gru_b.run_batched([0, 1, 2, 3], bp_gru, batch_size=4)
    for a, b in zip(ev_gru_s.all_metrics, ev_gru_b.all_metrics):
        _assert_metrics_close(a, b, tol=1e-5)

    # 8b. Standard nn.LSTM with tuple state (num_layers, B, H) using state_batch_dim=1
    torch.manual_seed(23)
    lstm = _TinyLSTMPolicy(obs_dim, hidden=16, num_layers=2).eval()

    class _SeqLSTM(BasePlanner):
        def __init__(self):
            super().__init__(horizon=1, action_dim=2, action_lb=np.array([-1.0, -1.0]), action_ub=np.array([1.0, 1.0]))
            self.hc = None

        @property
        def population_size(self):
            return 1

        def plot(self, ax, state, axis_limits=None):
            pass

        def reset(self):
            self.hc = None

        def plan(self, current_step=0, obs=None, extract_trajectories=False):
            if self.hc is None:
                self.hc = (torch.zeros(2, 1, 16), torch.zeros(2, 1, 16))
            with torch.inference_mode():
                y, self.hc = lstm(torch.from_numpy(np.ascontiguousarray(obs[None, :], dtype=np.float32)), self.hc)
            return y[0].numpy()

    ev_ls_s = Evaluator(
        EvaluatorConfig(split="validation", num_maps=4, episode_length=25, num_workers=1, batch_size=1, output_dir=str(tmp_path / "tp_ls_s")),
        lambda env, ac, op, ei: _SeqLSTM(), other_idm,
    )
    ev_ls_s.run([0, 1, 2, 3])
    ev_ls_b = Evaluator(
        EvaluatorConfig(split="validation", num_maps=4, episode_length=25, num_workers=1, batch_size=4, output_dir=str(tmp_path / "tp_ls_b")),
        lambda env, ac, op, ei: _SeqLSTM(), other_idm,
    )
    bp_lstm = TorchPolicyBatchPlanner(
        lstm,
        device="cpu",
        init_state_fn=lambda B, d: (torch.zeros(2, B, 16, device=d), torch.zeros(2, B, 16, device=d)),
        state_batch_dim=1,
    )
    ev_ls_b.run_batched([0, 1, 2, 3], bp_lstm, batch_size=4)
    for a, b in zip(ev_ls_s.all_metrics, ev_ls_b.all_metrics):
        _assert_metrics_close(a, b, tol=1e-5)

    # 8c. Snapshot-based model (requires_observations=False, requires_snapshots=True)
    torch.manual_seed(31)
    snap_mlp = _TinyMLP(8, 2, hidden=16).eval()
    bp_snap = TorchPolicyBatchPlanner(snap_mlp, device="cpu", requires_observations=False, clip_actions=(-0.5, 0.5))
    ev_snap = Evaluator(
        EvaluatorConfig(split="validation", num_maps=4, episode_length=20, num_workers=1, batch_size=4, output_dir=str(tmp_path / "tp_snap")),
        lambda env, ac, op, ei: _SeqGRU(), other_idm,
    )
    ev_snap.run_batched([0, 1, 2, 3], bp_snap, batch_size=4)
    assert len(ev_snap.all_metrics) == 4
    # Empty active mask edge case
    zero_out = bp_snap.plan_batch(0, np.zeros(4, dtype=bool), snapshots={"agents": np.zeros((4, 1, 8), dtype=np.float32)})
    assert zero_out.shape == (4, 2)

    # 8d. CUDA TorchPolicyBatchPlanner parity (when GPU is visible)
    if torch.cuda.is_available():
        gru_cu = _TinyGRUCellPolicy(obs_dim, hidden=24).cuda().eval()
        gru_cu.load_state_dict(gru.state_dict())
        bp_cu = TorchPolicyBatchPlanner(
            gru_cu, device="cuda", init_state_fn=lambda B, d: torch.zeros(B, 24, device=d)
        )
        ev_cu = Evaluator(
            EvaluatorConfig(split="validation", num_maps=4, episode_length=25, num_workers=1, batch_size=4, output_dir=str(tmp_path / "tp_cu")),
            lambda env, ac, op, ei: _SeqGRU(), other_idm,
        )
        ev_cu.run_batched([0, 1, 2, 3], bp_cu, batch_size=4)
        for a, b in zip(ev_gru_s.all_metrics, ev_cu.all_metrics):
            _assert_metrics_close(a, b, tol=1e-4)


# ---------------------------------------------------------------------------
# 9. PolicyEnsemble bit-exact parity
# ---------------------------------------------------------------------------


def test_policy_ensemble_forward_parity(tmp_path: Path):
    """PolicyEnsemble.forward_all / forward_all_with_values match naive per-member forward bit-for-bit."""
    root = _write_split(tmp_path, [_make_map(0, n_agents=4, n_lanes=8, traj_len=20)])
    env = Drive(
        data_root=str(root), split="validation", num_maps=1, map_id=0, use_all_maps=False,
        action_type="continuous", dynamics_model="classic", control_mode="control_evaluation",
        episode_length=20, num_agents=32,
    )
    try:
        obs, _ = env.reset()
        ckpts = []
        for s in (1, 2, 3):
            torch.manual_seed(s)
            p = PPOPlanner(env, 0, np.array([-1.0, -1.0]), np.array([1.0, 1.0]), PPOConfig(device="cpu", weights_path=""))
            cp = str(tmp_path / f"ens_{s}.pt")
            torch.save({"model_state_dict": p.policy.state_dict()}, cp)
            ckpts.append(cp)

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev_str in devices:
            ens = PolicyEnsemble(ckpts, env, PPOConfig(device=dev_str, weights_path=ckpts[0]))
            ref_members = [
                PPOPlanner(env, 0, np.array([-1.0, -1.0]), np.array([1.0, 1.0]), PPOConfig(device=dev_str, weights_path=cp))
                for cp in ckpts
            ]
            for inp in (obs[0], obs[:3]):
                logits_opt, vals_opt = ens.forward_all_with_values(inp)
                inp_2d = np.atleast_2d(inp)
                for m_idx, rm in enumerate(ref_members):
                    t_in = torch.as_tensor(inp_2d, dtype=torch.float32, device=rm.device)
                    if rm.lstm_h is None or rm.lstm_h.shape[0] != inp_2d.shape[0]:
                        rm.lstm_h = torch.zeros(inp_2d.shape[0], rm.config.hidden_size, device=rm.device)
                        rm.lstm_c = torch.zeros(inp_2d.shape[0], rm.config.hidden_size, device=rm.device)
                    st = {"lstm_h": rm.lstm_h, "lstm_c": rm.lstm_c}
                    with torch.no_grad():
                        ref_l, ref_v = rm.policy.forward_eval(t_in, st)
                    rm.lstm_h, rm.lstm_c = st["lstm_h"], st["lstm_c"]
                    got_l = logits_opt[m_idx]
                    if isinstance(ref_l, (list, tuple)):
                        for gl, rl in zip(got_l, ref_l):
                            assert torch.equal(gl, rl)
                    else:
                        assert torch.equal(got_l, ref_l)
                    assert vals_opt[m_idx] == float(ref_v.mean().item())
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 10. sample_logits_action_only bit-exact RNG parity
# ---------------------------------------------------------------------------


def test_sample_logits_action_only_bitexact_rng():
    """sample_logits_action_only matches sample_logits(logits)[0] bit-for-bit on CPU and CUDA."""
    devices = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])
    for dev in devices:
        torch.manual_seed(1234)
        cases = [
            torch.randn(16, 91, device=dev),
            torch.randn(11, device=dev),
            [torch.randn(16, 91, device=dev)],
            [torch.randn(16, 7, device=dev), torch.randn(16, 7, device=dev)],
            [torch.randn(16, 7, device=dev), torch.randn(16, 13, device=dev)],
            torch.distributions.Normal(torch.randn(16, 2, device=dev), torch.rand(16, 2, device=dev) + 0.1),
            torch.tensor([[float("nan"), 0.0, float("inf")], [-1.0, 2.0, 0.5]], device=dev),
        ]
        for logits in cases:
            torch.manual_seed(9876)
            ref_act, _, _ = pufferlib.pytorch.sample_logits(logits)
            torch.manual_seed(9876)
            fast_act = pufferlib.pytorch.sample_logits_action_only(logits)
            assert fast_act.dtype == ref_act.dtype
            assert fast_act.shape == ref_act.shape
            assert torch.equal(fast_act, ref_act)


# ---------------------------------------------------------------------------
# 11. scoped_wavefront_torch_threads contract
# ---------------------------------------------------------------------------


def test_scoped_wavefront_torch_threads_contract(monkeypatch):
    """Thread scoper caps unconfigured large thread pools, restores on exit/error, and respects OMP_NUM_THREADS."""
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    orig = torch.get_num_threads()
    try:
        # Small thread count is untouched
        torch.set_num_threads(2)
        with scoped_wavefront_torch_threads(c_workers=4):
            assert torch.get_num_threads() == 2
        assert torch.get_num_threads() == 2

        # Large thread count is capped and restored even across exceptions
        torch.set_num_threads(24)
        with pytest.raises(RuntimeError):
            with scoped_wavefront_torch_threads(c_workers=4):
                assert torch.get_num_threads() == 4
                raise RuntimeError("boom")
        assert torch.get_num_threads() == 24

        # Explicit OMP_NUM_THREADS is never overridden
        monkeypatch.setenv("OMP_NUM_THREADS", "24")
        with scoped_wavefront_torch_threads(c_workers=4):
            assert torch.get_num_threads() == 24
        assert torch.get_num_threads() == 24
    finally:
        torch.set_num_threads(orig)


# ---------------------------------------------------------------------------
# 12. WOSAC collect_simulated_trajectories & collect_custom_policy_rollouts
# ---------------------------------------------------------------------------


def test_wosac_collect_simulated_and_custom_rollouts_parity(tmp_path: Path):
    """WOSAC collect_simulated_trajectories and collect_custom_policy_rollouts match ref & restore threads."""
    maps = [_make_map(i, n_agents=4, n_lanes=8, traj_len=30) for i in range(2)]
    root = _write_split(tmp_path, maps)

    env = Drive(
        data_root=str(root),
        split="validation",
        num_maps=2,
        use_all_maps=True,
        num_workers=2,
        action_type="continuous",
        dynamics_model="classic",
        control_mode="control_wosac",
        goal_behavior=2,
        episode_length=30,
        init_steps=5,
        num_agents=8,
    )
    try:
        obs_dim = env.num_obs
        torch.manual_seed(42)
        net = _TinyMLP(obs_dim, 2).eval()

        class _WosacPolicy(nn.Module):
            hidden_size = 16

            def forward_eval(self, ob_t, state):
                mu = net(ob_t)
                return torch.distributions.Normal(mu, torch.full_like(mu, 0.05)), torch.zeros(ob_t.shape[0], 1, device=ob_t.device)

        prev_threads = torch.get_num_threads()
        ev = WOSACEvaluator({"eval": {"wosac_num_rollouts": 2, "wosac_init_steps": 81}, "realism": {"device": "cpu"}})
        torch.manual_seed(321)
        traj = ev.collect_simulated_trajectories({"train": {"device": "cpu", "use_rnn": False}}, env, _WosacPolicy())
        assert torch.get_num_threads() == prev_threads
        assert traj["x"].shape == (env.num_agents, 2, 10)
        assert traj["id"].shape == (env.num_agents, 2, 10)
        # Verify exact parity vs direct sample_logits reference
        torch.manual_seed(321)
        obs_r, _ = env.reset()
        ref_x0 = np.empty((env.num_agents, 10), dtype=np.float32)
        for t in range(10):
            ref_x0[:, t] = env.get_global_agent_state()["x"]
            with torch.inference_mode():
                mu = net(torch.from_numpy(obs_r))
                dist = torch.distributions.Normal(mu, torch.full_like(mu, 0.05))
                act, _, _ = pufferlib.pytorch.sample_logits(dist)
                act_np = np.clip(act.numpy().reshape(env.action_space.shape), env.action_space.low, env.action_space.high)
            obs_r, _, _, _, _ = env.step(act_np)
        assert np.array_equal(traj["x"][:, 0, :], ref_x0)

        # Custom policy rollout parity
        def _custom_fn(step, e, obs):
            with torch.inference_mode():
                return net(torch.from_numpy(obs)).numpy()

        gt, sim, valid, _, _ = collect_custom_policy_rollouts(env, _custom_fn, num_rollouts=2, sim_steps=10)
        assert torch.get_num_threads() == prev_threads
        assert sim["x"].shape == (env.num_agents, 2, 10)
        assert valid.shape == (env.num_agents, 2, 10)
        # Deterministic policy produces identical rollouts 0 and 1
        assert np.array_equal(sim["x"][:, 0, :], sim["x"][:, 1, :])
    finally:
        env.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_wavefront_and_wosac_pinned_staging_parity(tmp_path: Path, monkeypatch):
    """Exercise CUDA pinned H2D staging in WavefrontEgo/Traffic adapters and WOSAC rollout paths."""
    from pufferlib.evaluation.config import ActionConfig
    from pufferlib.ocean.benchmark.eval_realism import _evaluate_batch

    maps = [_make_map(i, n_agents=6, n_lanes=10, traj_len=25, spacing=11.0 + i) for i in range(4)]
    root = _write_split(tmp_path, maps)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(root))

    env_c = Drive(
        data_root=str(root), split="validation", num_maps=1, map_id=0, use_all_maps=False,
        action_type="continuous", dynamics_model="classic", control_mode="control_evaluation",
        episode_length=25, num_agents=32,
    )
    torch.manual_seed(77)
    ppo = PPOPlanner(env_c, 0, np.array([-1.0, -1.0]), np.array([1.0, 1.0]), PPOConfig(device="cuda", weights_path=""))
    ppo_ckpt = str(tmp_path / "ppo_cu.pt")
    torch.save({"model_state_dict": ppo.policy.state_dict()}, ppo_ckpt)
    env_c.close()

    # 1. WavefrontEgoPolicyAdapter + WavefrontTrafficPolicyAdapter on CUDA vs batch_size=1
    ppo_ego_cfg = {"eval": {"episode_length": 25}, "planner": {"type": "ppo", "ppo": {"weights_path": ppo_ckpt, "device": "cuda"}}}
    ppo_traf_cfg = {"eval": {"episode_length": 25}, "traffic": {"type": "ppo", "ppo": {"weights_path": ppo_ckpt, "device": "cuda"}}}
    ev_s = Evaluator(
        EvaluatorConfig(split="validation", num_maps=4, episode_length=25, num_workers=1, batch_size=1, output_dir=str(tmp_path / "cu_wf_s")),
        functools.partial(create_ego_planner, ppo_ego_cfg),
        functools.partial(create_traffic_controller, ppo_traf_cfg),
    )
    ev_w = Evaluator(
        EvaluatorConfig(split="validation", num_maps=4, episode_length=25, num_workers=1, batch_size=4, output_dir=str(tmp_path / "cu_wf_w")),
        functools.partial(create_ego_planner, ppo_ego_cfg),
        functools.partial(create_traffic_controller, ppo_traf_cfg),
    )
    ev_s.run([0, 1, 2, 3])
    ev_w.run([0, 1, 2, 3])
    assert len(ev_s.all_metrics) == 4 and len(ev_w.all_metrics) == 4
    for a, b in zip(ev_s.all_metrics, ev_w.all_metrics):
        _assert_metrics_close(a, b, tol=1e-4)

    # 2. _run_ppo_family_rollouts on CUDA (pinned H2D + sample_logits_action_only)
    env_w = Drive(
        data_root=str(root), split="validation", num_maps=2, use_all_maps=True, num_workers=2,
        action_type="continuous", dynamics_model="classic", control_mode="control_wosac",
        goal_behavior=2, episode_length=25, init_steps=5, num_agents=12,
    )
    try:
        torch.manual_seed(555)
        _, sim_cu, valid_cu, _, _ = _evaluate_batch(
            env_w,
            "ppo",
            {"weights_path": ppo_ckpt, "device": "cuda", "temperature": 1.0, "batch_size": 16},
            ActionConfig(),
            num_rollouts=2,
            sim_steps=8,
            episode_length=25,
        )
        assert sim_cu["x"].shape == (env_w.num_agents, 2, 8)
        assert valid_cu.shape == (env_w.num_agents, 2, 8)
        assert np.all(np.isfinite(sim_cu["x"]))

        # 3. WOSACEvaluator.collect_simulated_trajectories on CUDA
        obs_dim = env_w.num_obs
        net_cu = _TinyMLP(obs_dim, 2).cuda().eval()

        class _CudaWosacPolicy(nn.Module):
            hidden_size = 16

            def forward_eval(self, ob_t, state):
                mu = net_cu(ob_t)
                return torch.distributions.Normal(mu, torch.full_like(mu, 0.05)), torch.zeros(ob_t.shape[0], 1, device=ob_t.device)

        wev = WOSACEvaluator({"eval": {"wosac_num_rollouts": 2, "wosac_init_steps": 83}, "realism": {"device": "cpu"}})
        torch.manual_seed(888)
        traj_cu = wev.collect_simulated_trajectories({"train": {"device": "cuda", "use_rnn": False}}, env_w, _CudaWosacPolicy())
        assert traj_cu["x"].shape == (env_w.num_agents, 2, 8)
        assert np.all(np.isfinite(traj_cu["x"]))

        # 4. Multi-chunk _run_ppo_family_rollouts on CUDA (total_agents > ppo_batch_size):
        # verify zero pinned-memory H2D data race across 4 chunks/step x 20 steps.
        from pufferlib.ocean.benchmark.eval_realism import _run_ppo_family_rollouts

        tot_ag, f_dim, ch_sz = 2048, 512, 512

        class _ChunkTagEnv:
            num_agents = tot_ag
            num_envs = 1
            num_workers = 1
            resample_frequency = 0
            placeholder_agents = False
            dynamics_model = "classic"
            max_partner_objects = 31
            partner_features = 8
            max_road_objects = 128
            road_features = 7
            num_obs = f_dim

            def __init__(self):
                self.observations = np.zeros((tot_ag, f_dim), dtype=np.float32)
                for c in range(4):
                    self.observations[c * ch_sz : (c + 1) * ch_sz, :] = float(c + 1)

            def reset(self):
                return self.observations, {}

            def step(self, _actions):
                return self.observations, np.zeros(tot_ag), np.zeros(tot_ag), np.zeros(tot_ag), {}

            def get_global_agent_state(self):
                z = np.zeros(tot_ag, dtype=np.float32)
                return {"x": z, "y": z, "z": z, "heading": z, "id": np.arange(tot_ag, dtype=np.int32)}

        class _ChunkVerifyWrapper(nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()
                self.W = nn.Parameter(torch.randn(f_dim, f_dim) * 0.001)
                self.checks = []
                self.idx = 0

            def load_state_dict(self, *a, **k):
                return type("_R", (), {"missing_keys": []})()

            def forward_eval(self, ob, state):
                vmin, vmax = ob.min(), ob.max()
                x = ob
                for _ in range(3):
                    x = x @ self.W
                self.checks.append((self.idx % 4 + 1, vmin, vmax))
                self.idx += 1
                return torch.zeros((ob.shape[0], 91), device=ob.device), torch.zeros((ob.shape[0], 1), device=ob.device)

        holder = []

        def _mk_wrap(*a, **k):
            w = _ChunkVerifyWrapper()
            holder.append(w)
            return w

        msim = {k: np.zeros((tot_ag, 1, 20), np.float32 if k != "id" else np.int32) for k in ("x", "y", "z", "heading", "id")}
        mval = np.ones((tot_ag, 1, 20), dtype=bool)
        with mock.patch("pufferlib.models.LSTMWrapper", side_effect=_mk_wrap), mock.patch(
            "pufferlib.checkpoints.load_weights_state_dict", return_value={}
        ):
            _run_ppo_family_rollouts(
                _ChunkTagEnv(), "ppo", {"device": "cuda:0", "batch_size": ch_sz, "temperature": 1.0, "weights_path": "d"},
                1, 20, tot_ag, msim, mval, viz=False, viz_maps=0, output_dir=str(tmp_path),
            )
        assert len(holder[0].checks) == 80
        for exp, vmin, vmax in holder[0].checks:
            assert float(vmin.item()) == exp and float(vmax.item()) == exp
    finally:
        env_w.close()


# ---------------------------------------------------------------------------
# 13. Regression tests for review fixes (C numpy types, BbxEntityList, adapters, actor-only)
# ---------------------------------------------------------------------------


def test_review_fixes_lane_numpy_types_entity_list_and_adapters(tmp_path: Path, monkeypatch):
    """Cover numpy scalar lane types, BbxEntityList post-object-read fast path, TorchPolicyBatchPlanner
    aux-tuple/bf16/nested-tensor inputs, mid-episode fallback isolation, and forward_actor_only parity."""
    # 1. NumPy scalar "type" fields in C lane helpers
    lanes_np = [
        {"type": np.int64(4), "traj_x": np.array([0.0, 100.0]), "traj_y": np.array([0.0, 0.0])},
        {"type": np.int32(4), "traj_x": np.array([0.0, 100.0]), "traj_y": np.array([3.5, 3.5])},
    ]
    assert ego_crossed_lane_divider([(50.0, 1.75)], 2.0, lanes_np) is True
    assert _nearest_lane_heading(50.0, 1.75, lanes_np) == 0.0
    lanes_f32 = [{"type": np.float32(4.0), "traj_x": [0.0, 10.0], "traj_y": [0.0, 10.0]}]
    assert abs(_nearest_lane_heading(5.0, 5.0, lanes_f32) - math.pi / 4.0) < 1e-12

    # 2. BbxEntityList keeps asset fast path after object slots are accessed, and still reflects lane edits
    maps = [_make_map(i, n_agents=6, n_lanes=12, traj_len=20) for i in range(2)]
    root = _write_split(tmp_path, maps)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(root))
    env = Drive(
        data_root=str(root), split="validation", num_maps=1, map_id=0, use_all_maps=False,
        action_type="continuous", dynamics_model="jerk", reward_conditioning=True,
        control_mode="control_evaluation", episode_length=20, num_agents=32,
    )
    try:
        obs, _ = env.reset()
        st = env.get_state()[0]
        entities = st["entities"]
        for k in range(6):
            _ = entities[k]  # read objects just like find_colliding_entity
        ref_mat = list(entities)
        lanes_only = [e for e in ref_mat if e["type"] == 4]
        qx = float(lanes_only[0]["traj_x"][1])
        qy = 0.5 * (float(lanes_only[0]["traj_y"][1]) + float(lanes_only[1]["traj_y"][1]))
        assert binding.nearest_lane_heading(qx, qy, entities) == binding.nearest_lane_heading(qx, qy, ref_mat)
        assert binding.check_ego_crossed_lane_divider([(qx, qy)], 2.0, entities) is True
        # Mutate a road lane dict and verify C observes the mutation
        entities[6]["traj_x"] = [0.0, 100.0]
        entities[6]["traj_y"] = [0.0, 100.0]
        assert abs(binding.nearest_lane_heading(50.0, 50.0, entities) - math.pi / 4.0) < 1e-12

        # 3. DriveConditionedPaper.forward_actor_only is 0-ULP bit-exact vs forward()[0]
        cp = ConditionedPaperPlanner(env, 0, np.array([-1.0, -1.0]), np.array([1.0, 1.0]), ConditionedPaperConfig(device="cpu"))
        obs_t = torch.from_numpy(np.ascontiguousarray(obs, dtype=np.float32))
        with torch.inference_mode():
            ref_act, _ = cp.policy(obs_t)
            fast_act = cp.policy.forward_actor_only(obs_t)
            for r, f in zip(ref_act, fast_act):
                assert torch.equal(r, f)
    finally:
        env.close()

    # 4. TorchPolicyBatchPlanner edge cases: (actions, aux_tensor), bf16 partial active_mask, dict/Tensor transform
    class _AuxModel(nn.Module):
        def forward(self, x, h):
            return torch.zeros(x.shape[0], 2, device=x.device), torch.ones(x.shape[0], 1, device=x.device)

    bp_aux = TorchPolicyBatchPlanner(_AuxModel(), device="cpu", init_state_fn=lambda B, d: torch.zeros(B, 8, device=d))
    bp_aux.reset_batch(None, [0, 1], np.array([0, 0]))
    bp_aux.plan_batch(0, np.array([True, True]), obs=np.zeros((2, 10), dtype=np.float32))
    assert bp_aux._hidden_state.shape == (2, 8)
    bp_aux.plan_batch(1, np.array([True, False]), obs=np.zeros((2, 10), dtype=np.float32))
    assert bp_aux._hidden_state.shape == (2, 8)

    class _LinStateModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(10, 8)
            self.proj = nn.Linear(8, 8)
            self.head = nn.Linear(8, 2)

        def forward(self, x, h):
            h2 = self.proj(self.lin(x) + h)
            return self.head(h2), h2

    bp_bf16 = TorchPolicyBatchPlanner(
        _LinStateModel(), device="cpu",
        init_state_fn=lambda B, d: torch.zeros(B, 8, device=d, dtype=torch.float32),
        autocast_dtype=torch.bfloat16,
    )
    bp_bf16.reset_batch(None, [0, 1], np.array([0, 0]))
    bp_bf16.plan_batch(0, np.array([True, False]), obs=np.zeros((2, 10), dtype=np.float32))
    bp_bf16.plan_batch(1, np.array([True, True]), obs=np.zeros((2, 10), dtype=np.float32))
    assert bp_bf16._hidden_state.dtype == torch.float32

    bp_dict = TorchPolicyBatchPlanner(
        lambda d: d["x"][:, :2], device="cpu",
        obs_transform=lambda x, idx, step: {"x": torch.from_numpy(x)},
    )
    bp_dict.reset_batch(None, [0, 1], np.array([0, 0]))
    out_d = bp_dict.plan_batch(0, np.array([True, True]), obs=np.ones((2, 10), dtype=np.float32))
    assert np.allclose(out_d, 1.0)

    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
        bp_cu_t = TorchPolicyBatchPlanner(
            nn.Linear(10, 2).to(dev), device=dev,
            obs_transform=lambda x, idx, step: torch.from_numpy(x).to(dev),
        )
        bp_cu_t.reset_batch(None, [0, 1], np.array([0, 0]))
        out_cu = bp_cu_t.plan_batch(0, np.array([True, True]), obs=np.zeros((2, 10), dtype=np.float32))
        assert out_cu.shape == (2, 2)

    # 5. Mid-episode (step > 0) exception in WavefrontEgoPolicyAdapter isolates only the failing slot
    class _FailMap0Step3(BasePlanner):
        supports_batch_obs = True

        def __init__(self, map_id: int):
            super().__init__(horizon=1, action_dim=2, action_lb=np.array([-1.0, -1.0]), action_ub=np.array([1.0, 1.0]))
            self.fail_me = map_id == 0

        @property
        def population_size(self) -> int:
            return 1

        def plot(self, ax, state, axis_limits=None):
            pass

        def plan(self, current_step=0, obs=None, extract_trajectories=False):
            if current_step == 3 and (obs.ndim == 2 or self.fail_me):
                raise RuntimeError("step-3 failure on map 0")
            return np.zeros((obs.shape[0], 2), dtype=np.float32) if obs.ndim == 2 else np.zeros((2,), dtype=np.float32)

    ev_iso = Evaluator(
        EvaluatorConfig(split="validation", num_maps=2, episode_length=10, batch_size=2, num_workers=1, output_dir=str(tmp_path / "iso")),
        lambda e, ac, op, ei: _FailMap0Step3(int(e.map_ids[0])),
        lambda e, ac, ei: None,
    )
    ev_iso.run([0, 1])
    assert len(ev_iso.all_metrics) == 1 and ev_iso.all_metrics[0].map_id == 1

    # 6. Registry cache rejects partials with bound keywords and invalidates on sub-config change
    from pufferlib.evaluation._wavefront_adapters import extract_shareable_registry_spec

    cfg_a = {"eval": {"episode_length": 10}, "planner": {"type": "ppo", "ppo": {"weights_path": "x.pt", "device": "cpu"}}}
    assert extract_shareable_registry_spec(functools.partial(create_ego_planner, cfg_a, ego_agent_idx=0), "planner") is None
    sp_cpu = extract_shareable_registry_spec(functools.partial(create_ego_planner, cfg_a), "planner")
    cfg_b = {"eval": {"episode_length": 10}, "planner": {"type": "ppo", "ppo": {"weights_path": "x.pt", "device": "cuda"}}}
    sp_cuda = extract_shareable_registry_spec(functools.partial(create_ego_planner, cfg_b), "planner")
    assert sp_cpu is not None and sp_cuda is not None and sp_cpu[3] != sp_cuda[3]


# ---------------------------------------------------------------------------
# 14. Regression tests: CUDA TorchPolicyBatchPlanner pinned-mem race & seq/wf discrete parity
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_torch_policy_batch_planner_pinned_mem_no_race():
    """Verify TorchPolicyBatchPlanner has zero pinned-memory H2D race when action_transform does not sync."""
    B, D = 128, 1024
    dev = torch.device("cuda:0")
    W = torch.randn(D, D, device=dev) * 0.001
    checks: list[tuple[int, torch.Tensor, torch.Tensor]] = []

    class _SlowTagModel(nn.Module):
        def __init__(self, mat: torch.Tensor):
            super().__init__()
            self.register_buffer("W", mat)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            checks.append((x.shape[0], x.min(), x.max()))
            y = x
            if x.shape[1] == self.W.shape[0]:
                for _ in range(12):
                    y = y @ self.W
            return y[:, :2]

    model = _SlowTagModel(W).to(dev).eval()

    # 1. action_transform returns a CPU numpy array without triggering any host-device sync
    bp_np = TorchPolicyBatchPlanner(
        model,
        device=dev,
        action_transform=lambda _out: np.zeros((_out.shape[0], 2), dtype=np.float32),
    )
    bp_np.reset_batch(None, list(range(B)), np.zeros(B, dtype=np.int32))
    full_mask = np.ones(B, dtype=bool)
    partial_mask = np.zeros(B, dtype=bool)
    partial_mask[:64] = True
    for step in range(30):
        m = full_mask if step % 3 != 2 else partial_mask
        obs = np.full((B, D), float(step + 1), dtype=np.float32)
        out = bp_np.plan_batch(step, m, obs=obs)
        assert out.shape == (B, 2)
    bp_np.close_batch()
    torch.cuda.synchronize(dev)

    assert len(checks) == 30
    for step, (n_seen, vmin, vmax) in enumerate(checks):
        expected_n = B if step % 3 != 2 else 64
        assert n_seen == expected_n
        assert float(vmin.item()) == float(step + 1)
        assert float(vmax.item()) == float(step + 1)

    # 2. action_transform returns a CPU torch.Tensor (no CUDA sync) + shape reallocation mid-run
    checks.clear()
    bp_cpu_t = TorchPolicyBatchPlanner(
        model,
        device=dev,
        obs_transform=lambda x, idx, step: x if step < 8 else x[:, :512],
        action_transform=lambda _out: torch.zeros((_out.shape[0], 2), dtype=torch.float32),
    )
    bp_cpu_t.reset_batch(None, list(range(B)), np.zeros(B, dtype=np.int32))
    for step in range(16):
        obs = np.full((B, D), float(100 + step), dtype=np.float32)
        bp_cpu_t.plan_batch(step, full_mask, obs=obs)
    # Also verify reset_batch drains any pending H2D events safely before another batch
    bp_cpu_t.reset_batch(None, list(range(B)), np.zeros(B, dtype=np.int32))
    bp_cpu_t.plan_batch(16, full_mask, obs=np.full((B, D), 116.0, dtype=np.float32))
    bp_cpu_t.close_batch()
    torch.cuda.synchronize(dev)

    assert len(checks) == 17
    for step, (_, vmin, vmax) in enumerate(checks):
        assert float(vmin.item()) == float(100 + step)
        assert float(vmax.item()) == float(100 + step)

    # 3. Non-default CUDA stream + recurrent state + partial mask + device="cuda" (index=None)
    checks.clear()
    rec_checks: list[tuple[torch.Tensor, torch.Tensor]] = []

    class _SlowRecTagModel(nn.Module):
        def __init__(self, mat: torch.Tensor):
            super().__init__()
            self.register_buffer("W", mat)

        def forward(self, x: torch.Tensor, h: torch.Tensor):
            rec_checks.append((x.min(), x.max()))
            y = x
            for _ in range(10):
                y = y @ self.W
            return y[:, :2], h + 1.0

    bp_stream = TorchPolicyBatchPlanner(
        _SlowRecTagModel(W).to(dev).eval(),
        device="cuda",
        init_state_fn=lambda b, d: torch.zeros((b, 4), device=d),
        action_transform=lambda _out: np.zeros((_out.shape[0], 2), dtype=np.float32),
    )
    bp_stream.reset_batch(None, list(range(B)), np.zeros(B, dtype=np.int32))
    side_stream = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(side_stream):
        for step in range(20):
            m = full_mask if step % 2 == 0 else partial_mask
            bp_stream.plan_batch(step, m, obs=np.full((B, D), float(200 + step), dtype=np.float32))
    bp_stream.close_batch()
    torch.cuda.synchronize(dev)
    assert len(rec_checks) == 20
    for step, (vmin, vmax) in enumerate(rec_checks):
        assert float(vmin.item()) == float(200 + step)
        assert float(vmax.item()) == float(200 + step)

    # 4. _DeviceObsStaging back-to-back H2D without intermediate host sync
    from pufferlib.evaluation._wavefront_adapters import _DeviceObsStaging

    staging = _DeviceObsStaging(dev)
    st_checks: list[tuple[torch.Tensor, torch.Tensor]] = []
    for step in range(24):
        t = staging.to_tensor(np.full((B, D), float(300 + step), dtype=np.float32), torch)
        st_checks.append((t.min(), t.max()))
        y = t
        for _ in range(10):
            y = y @ W
    torch.cuda.synchronize(dev)
    for step, (vmin, vmax) in enumerate(st_checks):
        assert float(vmin.item()) == float(300 + step)
        assert float(vmax.item()) == float(300 + step)

    # 5. Multi-GPU non-default device (cuda:1 while default device is cuda:0) when >=2 GPUs visible
    if torch.cuda.device_count() >= 2:
        torch.cuda.set_device(0)
        dev1 = torch.device("cuda:1")
        W1 = torch.randn(D, D, device=dev1) * 0.001
        checks.clear()
        bp_d1 = TorchPolicyBatchPlanner(
            _SlowTagModel(W1).to(dev1).eval(),
            device=dev1,
            action_transform=lambda _out: np.zeros((_out.shape[0], 2), dtype=np.float32),
        )
        bp_d1.reset_batch(None, list(range(B)), np.zeros(B, dtype=np.int32))
        for step in range(16):
            bp_d1.plan_batch(step, full_mask, obs=np.full((B, D), float(400 + step), dtype=np.float32))
        bp_d1.close_batch()
        torch.cuda.synchronize(dev1)
        assert len(checks) == 16
        for step, (_, vmin, vmax) in enumerate(checks):
            assert float(vmin.item()) == float(400 + step)
            assert float(vmax.item()) == float(400 + step)


def test_sequential_vs_wavefront_discrete_action_parity(tmp_path: Path, monkeypatch):
    """Evaluator._evaluate_map (batch_size=1) matches wavefront (batch_size>1) bit-exact under action_type='discrete'."""
    from pufferlib.evaluation import _wavefront_adapters as wf_mod

    maps = [
        _make_map(0, n_agents=1, n_lanes=8, traj_len=25),  # solo ego
        _make_map(1, n_agents=3, n_lanes=8, traj_len=25),  # n_other == 2 edge case!
        _make_map(2, n_agents=6, n_lanes=8, traj_len=25, collision_setup="front"),
        _make_map(3, n_agents=6, n_lanes=8, traj_len=25, spacing=13.0),
    ]
    root = _write_split(tmp_path, maps)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(root))

    env_c = Drive(
        data_root=str(root), split="validation", num_maps=1, map_id=2, use_all_maps=False,
        action_type="continuous", dynamics_model="classic", control_mode="control_evaluation",
        episode_length=25, num_agents=32,
    )
    obs_dim = env_c.num_obs
    torch.manual_seed(17)
    ppo = PPOPlanner(env_c, 0, np.array([-1.0, -1.0]), np.array([1.0, 1.0]), PPOConfig(device="cpu", weights_path=""))
    ppo_ckpt = str(tmp_path / "ppo_disc_parity.pt")
    torch.save({"model_state_dict": ppo.policy.state_dict()}, ppo_ckpt)
    env_c.close()

    env_j = Drive(
        data_root=str(root), split="validation", num_maps=1, map_id=2, use_all_maps=False,
        action_type="continuous", dynamics_model="jerk", reward_conditioning=True,
        control_mode="control_evaluation", episode_length=25, num_agents=32,
    )
    torch.manual_seed(29)
    cp = ConditionedPaperPlanner(
        env_j, 0, np.array([-1.0, -1.0]), np.array([1.0, 1.0]), ConditionedPaperConfig(device="cpu", weights_path="")
    )
    cp_ckpt = str(tmp_path / "cp_disc_parity.pt")
    torch.save({"model_state_dict": cp.policy.state_dict()}, cp_ckpt)
    env_j.close()

    idm_cfg = {"eval": {"episode_length": 25}, "traffic": {"type": "idm", "idm": {"target_velocity": 12.0}}}
    cv_cfg = {"eval": {"episode_length": 25}, "traffic": {"type": "constant_velocity"}}
    ppo_ego_cfg = {"eval": {"episode_length": 25}, "planner": {"type": "ppo", "ppo": {"weights_path": ppo_ckpt, "device": "cpu"}}}
    ppo_traf_cfg = {"eval": {"episode_length": 25}, "traffic": {"type": "ppo", "ppo": {"weights_path": ppo_ckpt, "device": "cpu"}}}
    cp_ego_cfg = {"eval": {"episode_length": 25}, "planner": {"type": "conditioned_paper", "conditioned_paper": {"weights_path": cp_ckpt, "device": "cpu"}}}
    other_idm = functools.partial(create_traffic_controller, idm_cfg)
    other_cv = functools.partial(create_traffic_controller, cv_cfg)
    ego_map = {0: 0, 1: 0, 2: 0, 3: 2}

    # 1. Built-in PPOPlanner (returns continuous (2,)) + IDM traffic: batch_size=1 vs batch_size=4
    ev_ppo_s = Evaluator(
        EvaluatorConfig(split="validation", num_maps=4, episode_length=25, action_type="discrete", num_workers=1, batch_size=1, output_dir=str(tmp_path / "dp_ppo_s")),
        functools.partial(create_ego_planner, ppo_ego_cfg), other_idm,
    )
    ev_ppo_w = Evaluator(
        EvaluatorConfig(split="validation", num_maps=4, episode_length=25, action_type="discrete", num_workers=1, batch_size=4, output_dir=str(tmp_path / "dp_ppo_w")),
        functools.partial(create_ego_planner, ppo_ego_cfg), other_idm,
    )
    ev_ppo_s.run([0, 1, 2, 3], ego_agent_indices=ego_map)
    ev_ppo_w.run([0, 1, 2, 3], ego_agent_indices=ego_map)
    assert len(ev_ppo_s.all_metrics) == 4 and len(ev_ppo_w.all_metrics) == 4
    for a, b in zip(ev_ppo_s.all_metrics, ev_ppo_w.all_metrics):
        _assert_metrics_close(a, b, tol=1e-5)

    # 2. PPO ego + PPO traffic (returns continuous (n_other, 2)): batch_size=1 vs batch_size=4 (batched & fallback)
    ev_pt_s = Evaluator(
        EvaluatorConfig(split="validation", num_maps=4, episode_length=25, action_type="discrete", num_workers=1, batch_size=1, output_dir=str(tmp_path / "dp_pt_s")),
        functools.partial(create_ego_planner, ppo_ego_cfg),
        functools.partial(create_traffic_controller, ppo_traf_cfg),
    )
    ev_pt_w = Evaluator(
        EvaluatorConfig(split="validation", num_maps=4, episode_length=25, action_type="discrete", num_workers=1, batch_size=4, output_dir=str(tmp_path / "dp_pt_w")),
        functools.partial(create_ego_planner, ppo_ego_cfg),
        functools.partial(create_traffic_controller, ppo_traf_cfg),
    )
    ev_pt_fb = Evaluator(
        EvaluatorConfig(split="validation", num_maps=4, episode_length=25, action_type="discrete", num_workers=1, batch_size=4, output_dir=str(tmp_path / "dp_pt_fb")),
        functools.partial(create_ego_planner, ppo_ego_cfg),
        functools.partial(create_traffic_controller, ppo_traf_cfg),
    )
    ev_pt_s.run([0, 1, 2, 3], ego_agent_indices=ego_map)
    ev_pt_w.run([0, 1, 2, 3], ego_agent_indices=ego_map)
    with mock.patch.object(wf_mod.WavefrontTrafficPolicyAdapter, "try_create", return_value=None):
        ev_pt_fb.run([0, 1, 2, 3], ego_agent_indices=ego_map)
    assert len(ev_pt_s.all_metrics) == 4 and len(ev_pt_w.all_metrics) == 4 and len(ev_pt_fb.all_metrics) == 4
    for a, b, c in zip(ev_pt_s.all_metrics, ev_pt_w.all_metrics, ev_pt_fb.all_metrics):
        _assert_metrics_close(a, b, tol=1e-5)
        _assert_metrics_close(a, c, tol=1e-5)

    # 3. Custom discrete ego + custom discrete traffic (including n_other == 2 shape (2,) edge case!)
    torch.manual_seed(53)
    mlp_d = _TinyMLP(obs_dim, out_dim=91).eval()

    class _CustomDiscTraffic(BasePlanner):
        supports_batch_obs = True

        def __init__(self):
            super().__init__(horizon=1, action_dim=2, action_lb=np.array([-1.0, -1.0]), action_ub=np.array([1.0, 1.0]))

        @property
        def population_size(self) -> int:
            return 1

        def plot(self, ax, state, axis_limits=None):
            pass

        def plan(self, current_step=0, obs=None, extract_trajectories=False):
            n = int(np.atleast_2d(obs).shape[0])
            return np.full((n,), 45, dtype=np.int32)

    ev_cd_s = Evaluator(
        EvaluatorConfig(split="validation", num_maps=4, episode_length=25, action_type="discrete", num_workers=1, batch_size=1, output_dir=str(tmp_path / "dp_cd_s")),
        lambda e, ac, op, ei: _CustomBatchObsPlanner(mlp_d, batch_capable=True, discrete=True),
        lambda e, ac, ei: _CustomDiscTraffic(),
    )
    ev_cd_w = Evaluator(
        EvaluatorConfig(split="validation", num_maps=4, episode_length=25, action_type="discrete", num_workers=1, batch_size=4, output_dir=str(tmp_path / "dp_cd_w")),
        lambda e, ac, op, ei: _CustomBatchObsPlanner(mlp_d, batch_capable=True, discrete=True),
        lambda e, ac, ei: _CustomDiscTraffic(),
    )
    ev_cd_s.run([0, 1, 2, 3], ego_agent_indices=ego_map)
    ev_cd_w.run([0, 1, 2, 3], ego_agent_indices=ego_map)
    assert len(ev_cd_s.all_metrics) == 4 and len(ev_cd_w.all_metrics) == 4
    for a, b in zip(ev_cd_s.all_metrics, ev_cd_w.all_metrics):
        _assert_metrics_close(a, b, tol=1e-5)

    # 4. ConditionedPaperPlanner in dynamics_model='jerk' + action_type='discrete' (batch_size=1 vs 4)
    ev_cp_s = Evaluator(
        EvaluatorConfig(
            split="validation", num_maps=4, episode_length=25, action_type="discrete",
            dynamics_model="jerk", reward_conditioning=True, creward_deterministic=True,
            num_workers=1, batch_size=1, output_dir=str(tmp_path / "dp_cp_s"),
        ),
        functools.partial(create_ego_planner, cp_ego_cfg), other_idm,
    )
    ev_cp_w = Evaluator(
        EvaluatorConfig(
            split="validation", num_maps=4, episode_length=25, action_type="discrete",
            dynamics_model="jerk", reward_conditioning=True, creward_deterministic=True,
            num_workers=1, batch_size=4, output_dir=str(tmp_path / "dp_cp_w"),
        ),
        functools.partial(create_ego_planner, cp_ego_cfg), other_idm,
    )
    ev_cp_s.run([0, 1, 2, 3])
    ev_cp_w.run([0, 1, 2, 3])
    assert len(ev_cp_s.all_metrics) == 4 and len(ev_cp_w.all_metrics) == 4
    for a, b in zip(ev_cp_s.all_metrics, ev_cp_w.all_metrics):
        _assert_metrics_close(a, b, tol=1e-5)

    # 5. ConstantVelocity non-ego traffic under action_type='discrete' (classic & jerk) + env_reward_overrides
    for dyn, neutral_idx in (("classic", 45), ("jerk", 7)):
        class _ProbeNeutralEgo(BasePlanner):
            requires_observations = False

            def __init__(self, env, idx_val):
                super().__init__(horizon=1, action_dim=2, action_lb=np.array([-1.0, -1.0]), action_ub=np.array([1.0, 1.0]))
                self._env = env
                self._idx_val = idx_val
                self.agent1_speeds: list[float] = []

            @property
            def population_size(self) -> int:
                return 1

            def plot(self, ax, state, axis_limits=None):
                pass

            def plan(self, current_step=0, obs=None, extract_trajectories=False):
                if current_step in (0, 8):
                    st = self._env.get_state()[0]
                    act_ids = st["active_agent_indices"]
                    if len(act_ids) > 1:
                        a1 = st["entities"][act_ids[1]]
                        self.agent1_speeds.append(math.hypot(float(a1["vx"]), float(a1["vy"])))
                return self._idx_val

        probed: list[_ProbeNeutralEgo] = []

        def _mk_probe(env, ac, op, ei, _idx=neutral_idx):
            p = _ProbeNeutralEgo(env, _idx)
            probed.append(p)
            return p

        ev_cv_s = Evaluator(
            EvaluatorConfig(
                split="validation", num_maps=2, episode_length=12, action_type="continuous",
                dynamics_model=dyn, goal_behavior=3, num_workers=1, batch_size=1,
                env_reward_overrides={"action_type": "discrete"},
                output_dir=str(tmp_path / f"dp_cv_s_{dyn}"),
            ),
            _mk_probe, other_cv,
        )
        ev_cv_w = Evaluator(
            EvaluatorConfig(
                split="validation", num_maps=2, episode_length=12, action_type="continuous",
                dynamics_model=dyn, goal_behavior=3, num_workers=1, batch_size=2,
                env_reward_overrides={"action_type": "discrete"},
                output_dir=str(tmp_path / f"dp_cv_w_{dyn}"),
            ),
            lambda e, ac, op, ei, _idx=neutral_idx: _ProbeNeutralEgo(e, _idx), other_cv,
        )
        ev_cv_s.run([1, 3])
        ev_cv_w.run([1, 3])
        assert len(ev_cv_s.all_metrics) == 2 and len(ev_cv_w.all_metrics) == 2
        for a, b in zip(ev_cv_s.all_metrics, ev_cv_w.all_metrics):
            _assert_metrics_close(a, b, tol=1e-5)
        # Non-ego CV agent1 in batch_size=1 must maintain constant speed (NOT brake via index 0!)
        for p in probed:
            assert len(p.agent1_speeds) == 2
            assert abs(p.agent1_speeds[1] - p.agent1_speeds[0]) < 1e-3


def test_c_native_pdm_viz_and_hybrid_discrete_parity_no_overflow(tmp_path: Path, monkeypatch):
    """Pure-C CV/PDM discrete paths use neutral actions (45/7), never overflow DriveBatch, and match wavefront/viz."""
    from pufferlib.planning.constant_velocity import ConstantVelocityPlanner
    from pufferlib.planning.idm import IDMPlanner

    maps = [
        _make_map(0, n_agents=4, n_lanes=8, traj_len=25, spacing=15.0),
        _make_map(1, n_agents=5, n_lanes=8, traj_len=25, spacing=15.0),
        _make_map(2, n_agents=6, n_lanes=8, traj_len=25, spacing=15.0),
    ]
    root = _write_split(tmp_path, maps)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(root))

    def _mk_cv_ego(env, ac, op, ei):
        lb, ub = ac.bounds
        return ConstantVelocityPlanner(env=env, agent_idx=ei, horizon=1, action_lb=lb, action_ub=ub)

    def _mk_idm_other(env, ac, ei):
        lb, ub = ac.bounds
        others = [i for i in range(env.num_agents) if i != ei]
        return IDMPlanner(env=env, agent_indices=others, horizon=40, action_lb=lb, action_ub=ub, target_velocity=12.0)

    # 1. Custom CV ego + IDM other under discrete (classic & jerk): batch_size=1 (vec_eval_episode_c_native) vs batch_size=3 (wavefront)
    for dyn in ("classic", "jerk"):
        ev_s = Evaluator(
            EvaluatorConfig(
                split="validation", num_maps=3, episode_length=20, action_type="discrete",
                dynamics_model=dyn, num_workers=1, batch_size=1, output_dir=str(tmp_path / f"cv_s_{dyn}"),
            ),
            _mk_cv_ego, _mk_idm_other,
        )
        ev_w = Evaluator(
            EvaluatorConfig(
                split="validation", num_maps=3, episode_length=20, action_type="discrete",
                dynamics_model=dyn, num_workers=1, batch_size=3, output_dir=str(tmp_path / f"cv_w_{dyn}"),
            ),
            _mk_cv_ego, _mk_idm_other,
        )
        ev_s.run([0, 1, 2])
        ev_w.run([0, 1, 2])
        assert len(ev_s.all_metrics) == 3 and len(ev_w.all_metrics) == 3
        for a, b in zip(ev_s.all_metrics, ev_w.all_metrics):
            _assert_metrics_close(a, b, tol=1e-6)
            assert abs(a.mean_speed_mps - 6.0) < 1e-3, f"CV ego braked in discrete {dyn}: v={a.mean_speed_mps}"

    # 2. Registry CV ego + IDM other (pure-C batch vs viz=True _evaluate_map with discrete _render_step title)
    cv_reg_cfg = {"eval": {"episode_length": 6}, "planner": {"type": "constant_velocity"}, "traffic": {"type": "idm", "idm": {"target_velocity": 12.0}}}
    ev_reg_c = Evaluator(
        EvaluatorConfig(split="validation", num_maps=2, episode_length=6, action_type="discrete", num_workers=1, batch_size=1, output_dir=str(tmp_path / "cv_reg_c")),
        functools.partial(create_ego_planner, cv_reg_cfg),
        functools.partial(create_traffic_controller, cv_reg_cfg),
    )
    ev_reg_v = Evaluator(
        EvaluatorConfig(split="validation", num_maps=2, episode_length=6, action_type="discrete", num_workers=1, batch_size=1, viz=True, output_dir=str(tmp_path / "cv_reg_v")),
        functools.partial(create_ego_planner, cv_reg_cfg),
        functools.partial(create_traffic_controller, cv_reg_cfg),
    )
    ev_reg_c.run([0, 1])
    ev_reg_v.run([0, 1])
    assert len(ev_reg_c.all_metrics) == 2 and len(ev_reg_v.all_metrics) == 2
    for a, b in zip(ev_reg_c.all_metrics, ev_reg_v.all_metrics):
        _assert_metrics_close(a, b, tol=1e-6)
    assert (tmp_path / "cv_reg_v" / "map_000" / "step_000.png").is_file()

    # 3. Registry PDM ego + CV traffic under discrete: pure-C vs viz=True (previously SIGABRT heap overflow in bbx_rollout_pdm_core!)
    pdm_cfg = {"eval": {"episode_length": 6}, "planner": {"type": "pdm", "pdm": {"horizon": 4, "proposal_other": "constant_velocity"}}, "traffic": {"type": "constant_velocity"}}
    ev_pdm_c = Evaluator(
        EvaluatorConfig(split="validation", num_maps=2, episode_length=6, action_type="discrete", num_workers=1, batch_size=1, output_dir=str(tmp_path / "pdm_c")),
        functools.partial(create_ego_planner, pdm_cfg),
        functools.partial(create_traffic_controller, pdm_cfg),
    )
    ev_pdm_v = Evaluator(
        EvaluatorConfig(split="validation", num_maps=2, episode_length=6, action_type="discrete", num_workers=1, batch_size=1, viz=True, output_dir=str(tmp_path / "pdm_v")),
        functools.partial(create_ego_planner, pdm_cfg),
        functools.partial(create_traffic_controller, pdm_cfg),
    )
    ev_pdm_c.run([0, 1])
    ev_pdm_v.run([0, 1])
    assert len(ev_pdm_c.all_metrics) == 2 and len(ev_pdm_v.all_metrics) == 2
    for a, b in zip(ev_pdm_c.all_metrics, ev_pdm_v.all_metrics):
        _assert_metrics_close(a, b, tol=1e-5)

    # 4. Hybrid counterfactual planner path in _evaluate_map under action_type="discrete"
    class _CounterfactualDiscreteHybrid(BasePlanner):
        def __init__(self):
            super().__init__(1, 2, np.array([-1.0, -1.0]), np.array([1.0, 1.0]))
            self._using_pdm = False
            self.last_counterfactual_action = np.array([0.0, 0.0], dtype=np.float32)
            self.last_counterfactual_mode = 0
            self.last_epistemic = 0.1

        @property
        def population_size(self) -> int:
            return 1

        def plot(self, ax, state, axis_limits=None):
            pass

        def plan(self, current_step=0, obs=None, extract_trajectories=False):
            self.last_counterfactual_action = np.array([0.0, 0.0], dtype=np.float32)
            self.last_counterfactual_mode = 0
            return np.array([0.0, 0.0], dtype=np.float32)

    ev_hyb_s = Evaluator(
        EvaluatorConfig(split="validation", num_maps=2, episode_length=10, action_type="discrete", num_workers=1, batch_size=1, output_dir=str(tmp_path / "hyb_s")),
        lambda e, ac, op, ei: _CounterfactualDiscreteHybrid(), _mk_idm_other,
    )
    ev_hyb_w = Evaluator(
        EvaluatorConfig(split="validation", num_maps=2, episode_length=10, action_type="discrete", num_workers=1, batch_size=2, output_dir=str(tmp_path / "hyb_w")),
        lambda e, ac, op, ei: _CounterfactualDiscreteHybrid(), _mk_idm_other,
    )
    ev_hyb_s.run([0, 1])
    ev_hyb_w.run([0, 1])
    assert len(ev_hyb_s.all_metrics) == 2 and len(ev_hyb_w.all_metrics) == 2
    for a, b in zip(ev_hyb_s.all_metrics, ev_hyb_w.all_metrics):
        _assert_metrics_close(a, b, tol=1e-6)
        assert abs(a.mean_speed_mps - 6.0) < 1e-3


def test_action_converter_bijection_and_run_batched_continuous_under_discrete(tmp_path: Path, monkeypatch):
    """ActionConverter maps normalized [-1,1] actions bijectively (91 classic, 12 jerk), and run_batched converts (B,2) continuous actions under discrete mode."""
    from pufferlib.evaluation.config import ActionConfig
    from pufferlib.evaluation.evaluator import ActionConverter

    # 1. Exact bijective round-trip for all 91 classic actions (matching PPOPlanner._build_action_luts)
    ac = ActionConfig()
    conv_c = ActionConverter(ac, dynamics_model="classic")
    accel_norm = ac.accel_values / np.max(np.abs(ac.accel_values))
    steer_norm = ac.steer_values / np.max(np.abs(ac.steer_values))
    all_c = np.array([[a, s] for a in accel_norm for s in steer_norm], dtype=np.float32)
    idx_batch_c = conv_c.to_index_batch(all_c)
    assert np.array_equal(idx_batch_c, np.arange(91, dtype=np.int32))
    assert all(conv_c.to_index(all_c[i]) == i for i in range(91))
    assert conv_c.neutral_index == 45

    # 2. Exact bijective round-trip for all 12 jerk actions
    conv_j = ActionConverter(ac, dynamics_model="jerk")
    j_long = np.array([-1.0, -4.0 / 15.0, 0.0, 1.0], dtype=np.float32)
    j_lat = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
    all_j = np.array([[a, s] for a in j_long for s in j_lat], dtype=np.float32)
    assert np.array_equal(conv_j.to_index_batch(all_j), np.arange(12, dtype=np.int32))
    assert conv_j.neutral_index == 7

    # 3. Evaluator.run_batched with continuous TorchPolicyBatchPlanner under action_type="discrete" matches sequential & wavefront
    maps = [
        _make_map(0, n_agents=4, n_lanes=8, traj_len=20, spacing=15.0),
        _make_map(1, n_agents=5, n_lanes=8, traj_len=20, spacing=15.0),
        _make_map(2, n_agents=6, n_lanes=8, traj_len=20, collision_setup="front"),
    ]
    root = _write_split(tmp_path, maps)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(root))

    env0 = Drive(
        data_root=str(root), split="validation", num_maps=1, map_id=0, use_all_maps=False,
        action_type="continuous", dynamics_model="classic", control_mode="control_evaluation",
        episode_length=20, num_agents=32,
    )
    obs_dim = env0.num_obs
    env0.close()

    torch.manual_seed(71)
    cont_mlp = _TinyMLP(obs_dim, out_dim=2).eval()
    idm_cfg = {"eval": {"episode_length": 20}, "traffic": {"type": "idm", "idm": {"target_velocity": 12.0}}}
    other_idm = functools.partial(create_traffic_controller, idm_cfg)

    ev_seq = Evaluator(
        EvaluatorConfig(split="validation", num_maps=3, episode_length=20, action_type="discrete", num_workers=1, batch_size=1, output_dir=str(tmp_path / "rbc_seq")),
        lambda e, a, op, ei: _CustomBatchObsPlanner(cont_mlp, batch_capable=True, discrete=False),
        other_idm,
    )
    ev_seq.run([0, 1, 2])

    bp_cont = TorchPolicyBatchPlanner(cont_mlp, device="cpu", action_type="continuous")
    ev_rb = Evaluator(
        EvaluatorConfig(split="validation", num_maps=3, episode_length=20, action_type="discrete", num_workers=1, batch_size=3, output_dir=str(tmp_path / "rbc_rb")),
        None,
        other_idm,
    )
    ev_rb.run_batched([0, 1, 2], bp_cont)
    assert len(ev_rb.all_metrics) == 3
    for a, b in zip(ev_seq.all_metrics, ev_rb.all_metrics):
        _assert_metrics_close(a, b, tol=1e-5)

    # Also test B == 1 with 1D (2,) continuous output in run_batched under discrete mode
    ev_rb1 = Evaluator(
        EvaluatorConfig(split="validation", num_maps=1, episode_length=20, action_type="discrete", num_workers=1, batch_size=1, output_dir=str(tmp_path / "rbc_rb1")),
        None,
        other_idm,
    )
    ev_rb1.run_batched([0], TorchPolicyBatchPlanner(cont_mlp, device="cpu", action_type="continuous"))
    assert len(ev_rb1.all_metrics) == 1
    _assert_metrics_close(ev_seq.all_metrics[0], ev_rb1.all_metrics[0], tol=1e-5)
