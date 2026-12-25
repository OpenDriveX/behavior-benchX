# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Comprehensive tests for custom-model closed-loop & WOSAC evaluation optimizations.

Covers:
- Wavefront multi-map Evaluator parity vs classic single-map Evaluator (continuous,
  discrete, non-zero ego entity indices, skipped/empty maps, collisions + at_fault,
  reward_components, custom non-IDM traffic, Hybrid & viz fallbacks, VRAM guard).
- BatchPlanner / Evaluator.run_batched parity (obs=ON, obs=OFF + C snapshots/roadgraphs).
- Drive(map_ids=..., skip_observations=True, skip_metrics=2), parallel vec_step,
  duplicate map_ids, idempotent close, error handling.
- Cached my_get() (env.get_state()) bit-exact parity and mutation isolation.
- Compact C batch extractors (snapshots, roadgraphs, WOSAC trajectory recorder).
- Persistent C thread pool fork safety.
- Hardware-adaptive resolve_eval_batch_size and EvaluatorConfig.batch_size validation.
- WOSAC custom-policy rollout parity (skip_metrics=2, parallel vec_step, obs=ON/OFF).
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from pufferlib.evaluation import Evaluator, EvaluatorConfig
from pufferlib.evaluation.evaluator import (
    _detect_unshared_torch_module_bytes,
    _is_factory_spawn_safe,
)
from pufferlib.hardware import GpuInfo, HardwareProfile, resolve_eval_batch_size
from pufferlib.ocean.benchmark.eval_realism import collect_custom_policy_rollouts
from pufferlib.ocean.benchmark.evaluator import WOSACEvaluator
from pufferlib.ocean.drive import binding
from pufferlib.ocean.drive.drive import Drive, save_map_binary
from pufferlib.planning.base import BasePlanner, BatchPlanner
from pufferlib.planning.constant_velocity import ConstantVelocityPlanner
from pufferlib.planning.idm import IDMPlanner


def _write_synthetic_map(
    bin_path: Path,
    unique_map_id: int,
    *,
    num_moving: int = 8,
    num_stationary: int = 2,
    with_roads: bool = True,
    short_goal: bool = False,
    force_collision: bool = False,
    empty: bool = False,
) -> None:
    """Create a deterministic synthetic Waymo-style binary map."""
    t_len = 91
    dt = 0.1
    objs = []
    oid = 1
    if not empty:
        for k in range(num_moving):
            if force_collision and k == 1:
                # Place a slow lead vehicle directly ahead of ego on lane 0 to guarantee collision
                lane_y = 0.0
                x0 = -7.0
                vx = 0.5
            else:
                lane_y = 0.0 if (k % 2 == 0) else 3.5
                x0 = -15.0 + (k // 2) * 11.0
                vx = 5.0 + 0.3 * (k % 4) + 0.05 * unique_map_id
            gx = x0 + (5.5 if (short_goal and k == 0) else vx * dt * (t_len - 1))
            objs.append(
                {
                    "id": oid,
                    "type": "vehicle",
                    "position": [{"x": x0 + vx * dt * t, "y": lane_y, "z": 0.0} for t in range(t_len)],
                    "velocity": [{"x": vx, "y": 0.0, "z": 0.0} for _ in range(t_len)],
                    "heading": [0.0 for _ in range(t_len)],
                    "valid": [1 for _ in range(t_len)],
                    "width": 2.0,
                    "length": 4.6,
                    "height": 1.6,
                    "goalPosition": {"x": gx, "y": lane_y, "z": 0.0},
                    "mark_as_expert": False,
                }
            )
            oid += 1

        for k in range(num_stationary):
            sx = -20.0 + k * 9.0
            sy = -5.5 if (k % 2 == 0) else 9.0
            objs.append(
                {
                    "id": oid,
                    "type": "vehicle",
                    "position": [{"x": sx, "y": sy, "z": 0.0} for t in range(t_len)],
                    "velocity": [{"x": 0.0, "y": 0.0, "z": 0.0} for _ in range(t_len)],
                    "heading": [0.0 for _ in range(t_len)],
                    "valid": [1 for _ in range(t_len)],
                    "width": 2.0,
                    "length": 4.4,
                    "height": 1.5,
                    "goalPosition": {"x": sx, "y": sy, "z": 0.0},
                    "mark_as_expert": False,
                }
            )
            oid += 1

    roads = []
    if with_roads:
        lane0 = [{"x": -30.0 + 2.0 * i, "y": 0.0, "z": 0.0} for i in range(90)]
        lane1 = [{"x": -30.0 + 2.0 * i, "y": 3.5, "z": 0.0} for i in range(90)]
        edge_b = [{"x": -30.0 + 2.0 * i, "y": -3.2, "z": 0.0} for i in range(90)]
        edge_t = [{"x": -30.0 + 2.0 * i, "y": 6.7, "z": 0.0} for i in range(90)]
        crosswalk = [
            {"x": 5.0, "y": -2.0, "z": 0.0},
            {"x": 8.0, "y": -2.0, "z": 0.0},
            {"x": 8.0, "y": 5.5, "z": 0.0},
            {"x": 5.0, "y": 5.5, "z": 0.0},
        ]
        roads = [
            {"id": 100, "type": "lane", "geometry": lane0},
            {"id": 101, "type": "lane", "geometry": lane1},
            {"id": 200, "type": "road_edge", "geometry": edge_b},
            {"id": 201, "type": "road_edge", "geometry": edge_t},
            {"id": 300, "type": "crosswalk", "map_element_id": 18, "geometry": crosswalk},
        ]

    map_data = {
        "name": f"custom_test_{unique_map_id}",
        "scenario_id": f"custom_test_{unique_map_id}",
        "sdc_track_index": 0,
        "objects": objs,
        "roads": roads,
        "tracks_to_predict": [
            {"track_index": i, "difficulty": 1} for i in range(min(num_moving, len(objs)))
        ],
    }
    save_map_binary(map_data, str(bin_path), unique_map_id)


def _assert_metrics_bitexact(ref_list, test_list, *, atol: float = 1e-12) -> None:
    assert len(ref_list) == len(test_list)
    for a, b in zip(ref_list, test_list):
        assert a.map_id == b.map_id
        assert a.num_steps == b.num_steps
        assert a.goal_reached == b.goal_reached
        for fld in (
            "total_reward",
            "final_goal_distance",
            "collision_rate",
            "offroad_rate",
            "at_fault_collision_rate",
            "episode_return",
            "lane_alignment_rate",
            "score_comfort",
            "score_l_align",
            "score_l_center",
            "mean_speed_mps",
        ):
            va, vb = getattr(a, fld), getattr(b, fld)
            if math.isnan(va) and math.isnan(vb):
                continue
            if math.isinf(va) and math.isinf(vb):
                continue
            assert abs(va - vb) <= atol, f"map {a.map_id} field {fld}: {va} != {vb}"
        assert set(a.reward_components.keys()) == set(b.reward_components.keys())
        for k in a.reward_components:
            assert abs(a.reward_components[k] - b.reward_components[k]) <= atol
            assert abs(a.reward_components_raw[k] - b.reward_components_raw[k]) <= atol


class _CustomObsPlanner(BasePlanner):
    def __init__(self, env, ego_idx, model, lb, ub, *, accel_bias: float = 0.45):
        super().__init__(horizon=1, action_dim=2, action_lb=lb, action_ub=ub)
        self.env = env
        self.agent_idx = ego_idx
        self.model = model
        self._accel_bias = accel_bias

    @property
    def population_size(self) -> int:
        return 1

    def plot(self, ax, state, axis_limits=None):
        pass

    def plan(self, current_step=0, obs=None, extract_trajectories=False):
        assert obs is not None and obs.ndim == 1
        gx, gy, v = float(obs[0]), float(obs[1]), float(obs[2])
        accel = float(np.clip(self._accel_bias - v * 0.4, -1.0, 1.0))
        steer = float(np.clip(math.atan2(gy, max(abs(gx), 1e-4)) * 0.25, -1.0, 1.0))
        return np.array([accel, steer], dtype=np.float32)


class _CustomStateNoObsPlanner(BasePlanner):
    """Scene-state custom planner opting out of RL observations (`requires_observations = False`)."""

    requires_observations = False

    def __init__(self, env, ego_idx, model, lb, ub):
        super().__init__(horizon=1, action_dim=2, action_lb=lb, action_ub=ub)
        self.env = env
        self.agent_idx = ego_idx
        self.model = model
        self._inited = False
        self._snap = None
        self._act = None
        self._gx = 0.0
        self._gy = 0.0

    @property
    def population_size(self) -> int:
        return 1

    def plot(self, ax, state, axis_limits=None):
        pass

    def plan(self, current_step=0, obs=None, extract_trajectories=False):
        if not self._inited:
            st = self.env.get_state()
            if isinstance(st, list):
                st = st[0]
            e = st["entities"][st["active_agent_indices"][self.agent_idx]]
            self._gx = float(e["goal_position_x"])
            self._gy = float(e["goal_position_y"])
            n_obj = binding.vec_get_num_objects(self.env.c_envs)
            self._snap = np.empty((max(1, n_obj), 8), dtype=np.float32)
            self._act = np.asarray(binding.vec_get_active_agent_indices(self.env.c_envs, 0), dtype=np.int64)
            self._inited = True
        binding.vec_get_eval_step_snapshot(self.env.c_envs, self.agent_idx, self._snap)
        row = self._snap[self._act[self.agent_idx]]
        dx, dy = self._gx - float(row[0]), self._gy - float(row[1])
        h = float(row[4])
        rel_x = dx * math.cos(h) + dy * math.sin(h)
        rel_y = -dx * math.sin(h) + dy * math.cos(h)
        spd = math.hypot(float(row[2]), float(row[3]))
        return np.array(
            [
                np.clip((8.0 - spd) * 0.25, -1.0, 1.0),
                np.clip(math.atan2(rel_y, max(abs(rel_x), 1e-3)) * 0.35, -1.0, 1.0),
            ],
            dtype=np.float32,
        )


class _CustomBatchedStatePlanner(BatchPlanner):
    requires_observations = False
    requires_snapshots = True

    def __init__(self):
        self.reset_calls = 0
        self.close_calls = 0
        self.seen_obs_sizes: list[int] = []
        self.ego_idx = None

    def reset_batch(self, env, map_ids, ego_action_indices):
        self.reset_calls += 1
        self.seen_obs_sizes.append(int(env.observations.size))
        self.ego_idx = ego_action_indices
        rg = env.get_batch_roadgraphs()
        assert len(rg["env_poly_offsets"]) == len(map_ids) + 1

    def plan_batch(self, current_step, active_mask, obs=None, snapshots=None):
        assert obs is None
        assert snapshots is not None
        B = active_mask.shape[0]
        out = np.zeros((B, 2), dtype=np.float32)
        ag = snapshots["agents"]
        goals = snapshots["ego_goals"]
        for i in np.flatnonzero(active_mask):
            row = ag[i, int(self.ego_idx[i])]
            dx, dy = float(goals[i, 0]) - float(row[0]), float(goals[i, 1]) - float(row[1])
            h = float(row[4])
            rel_x = dx * math.cos(h) + dy * math.sin(h)
            rel_y = -dx * math.sin(h) + dy * math.cos(h)
            spd = math.hypot(float(row[2]), float(row[3]))
            out[i, 0] = np.clip((8.0 - spd) * 0.25, -1.0, 1.0)
            out[i, 1] = np.clip(math.atan2(rel_y, max(abs(rel_x), 1e-3)) * 0.35, -1.0, 1.0)
        return out

    def close_batch(self):
        self.close_calls += 1


class _CustomTrafficObsPlanner(BasePlanner):
    """Non-IDM custom traffic planner reading multi-agent observations."""

    def __init__(self, lb, ub):
        super().__init__(horizon=1, action_dim=2, action_lb=lb, action_ub=ub)

    @property
    def population_size(self) -> int:
        return 1

    def plot(self, ax, state, axis_limits=None):
        pass

    def plan(self, current_step=0, obs=None, extract_trajectories=False):
        obs_2d = np.atleast_2d(obs)
        out = np.zeros((obs_2d.shape[0], 2), dtype=np.float32)
        out[:, 0] = np.clip(0.2 - obs_2d[:, 2] * 0.3, -1.0, 1.0)
        return out


# ---------------------------------------------------------------------------
# 1. Wavefront Evaluator & BatchPlanner Bit-Exact Parity
# ---------------------------------------------------------------------------


def test_wavefront_evaluator_bitexact_parity_obs_state_collision_and_skip(tmp_path: Path, monkeypatch):
    """Wavefront Evaluator & run_batched match classic single-map Evaluator bit-for-bit."""
    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True)
    # Mix normal maps, short-goal map, guaranteed-collision map, and empty map
    for mid in range(8):
        _write_synthetic_map(
            split_dir / f"map_{mid:06d}.bin",
            unique_map_id=mid,
            short_goal=(mid in (1, 5)),
            force_collision=(mid in (2, 6)),
            empty=(mid == 4),
        )
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(tmp_path))

    map_ids = list(range(8))
    # Include non-zero manifest ego entity index and an invalid/missing entity index (map 7)
    ego_map = {0: 0, 1: 0, 2: 0, 3: 2, 4: 0, 5: 1, 6: 0, 7: 999}
    shared_model = object()

    def other_idm(env, ac, ego_i):
        lb, ub = ac.bounds
        others = [i for i in range(env.num_agents) if i != ego_i]
        return IDMPlanner(env=env, agent_indices=others, horizon=1, action_lb=lb, action_ub=ub, target_velocity=15.0)

    # A. Custom obs-based planner (closure with .model)
    ego_obs = lambda env, ac, other, ego_i: _CustomObsPlanner(env, ego_i, shared_model, *ac.bounds)
    ev_seq = Evaluator(
        EvaluatorConfig(
            split="testing", episode_length=40, goal_behavior=3,
            output_dir=str(tmp_path / "o_seq"), batch_size=1, num_workers=1,
            env_reward_overrides={"num_maps": 1},
        ),
        ego_obs,
        other_idm,
    )
    ev_seq.run(map_ids, ego_agent_indices=ego_map)

    ev_wf = Evaluator(
        EvaluatorConfig(
            split="testing", episode_length=40, goal_behavior=3,
            output_dir=str(tmp_path / "o_wf"), batch_size=4, num_workers=4,
            env_reward_overrides={"num_maps": 1},
        ),
        ego_obs,
        other_idm,
    )
    ev_wf.run(map_ids, ego_agent_indices=ego_map)

    # Map 4 (empty) and Map 7 (ego entity 999 missing) skipped cleanly -> 6 maps
    assert [m.map_id for m in ev_seq.all_metrics] == [0, 1, 2, 3, 5, 6]
    _assert_metrics_bitexact(ev_seq.all_metrics, ev_wf.all_metrics)
    # Confirm at least one collision occurred and matched
    assert any(m.collision_rate > 0 for m in ev_wf.all_metrics)

    # B. Custom state planner with requires_observations=False: seq vs wavefront vs run_batched
    ego_state = lambda env, ac, other, ego_i: _CustomStateNoObsPlanner(env, ego_i, shared_model, *ac.bounds)
    ev_st_seq = Evaluator(
        EvaluatorConfig(
            split="testing", episode_length=40, goal_behavior=3,
            output_dir=str(tmp_path / "s_seq"), batch_size=1, num_workers=1,
            env_reward_overrides={"num_maps": 1},
        ),
        ego_state,
        other_idm,
    )
    ev_st_seq.run(map_ids, ego_agent_indices=ego_map)

    ev_st_wf = Evaluator(
        EvaluatorConfig(
            split="testing", episode_length=40, goal_behavior=3,
            output_dir=str(tmp_path / "s_wf"), batch_size=4, num_workers=4,
            env_reward_overrides={"num_maps": 1},
        ),
        ego_state,
        other_idm,
    )
    ev_st_wf.run(map_ids, ego_agent_indices=ego_map)
    _assert_metrics_bitexact(ev_st_seq.all_metrics, ev_st_wf.all_metrics)

    bp = _CustomBatchedStatePlanner()
    ev_st_batched = Evaluator(
        EvaluatorConfig(
            split="testing", episode_length=40, goal_behavior=3,
            output_dir=str(tmp_path / "s_batched"), batch_size=4, num_workers=4,
            env_reward_overrides={"num_maps": 1},
        ),
        ego_state,
        other_idm,
    )
    ev_st_batched.run_batched(map_ids, bp, ego_agent_indices=ego_map)
    _assert_metrics_bitexact(ev_st_seq.all_metrics, ev_st_batched.all_metrics)
    assert bp.reset_calls == 2 and bp.close_calls == 2
    # Second chunk skipped obs buffer allocation automatically after Chunk 0 discovered C-native traffic
    assert bp.seen_obs_sizes[1] == 0


def test_wavefront_custom_non_idm_traffic_and_fallbacks(tmp_path: Path, monkeypatch):
    """Wavefront matches single-map with custom non-IDM traffic, hybrid fallback, and all-empty chunks."""
    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True)
    for mid in range(4):
        _write_synthetic_map(split_dir / f"map_{mid:06d}.bin", unique_map_id=mid)
    _write_synthetic_map(split_dir / "map_000004.bin", unique_map_id=4, empty=True)
    _write_synthetic_map(split_dir / "map_000005.bin", unique_map_id=5, empty=True)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(tmp_path))

    shared_model = object()
    ego_f = lambda env, ac, other, ego_i: _CustomObsPlanner(env, ego_i, shared_model, *ac.bounds)
    other_custom = lambda env, ac, ego_i: _CustomTrafficObsPlanner(*ac.bounds)

    # Custom non-IDM traffic parity
    ev_seq = Evaluator(
        EvaluatorConfig(
            split="testing", episode_length=25, goal_behavior=3,
            output_dir=str(tmp_path / "t_seq"), batch_size=1, num_workers=1,
            env_reward_overrides={"num_maps": 1},
        ),
        ego_f,
        other_custom,
    )
    ev_seq.run([0, 1, 2, 3])

    ev_wf = Evaluator(
        EvaluatorConfig(
            split="testing", episode_length=25, goal_behavior=3,
            output_dir=str(tmp_path / "t_wf"), batch_size=4, num_workers=2,
            env_reward_overrides={"num_maps": 1},
        ),
        ego_f,
        other_custom,
    )
    ev_wf.run([0, 1, 2, 3])
    _assert_metrics_bitexact(ev_seq.all_metrics, ev_wf.all_metrics)

    # All-empty chunk skips cleanly without crashing
    ev_empty = Evaluator(
        EvaluatorConfig(
            split="testing", episode_length=25, goal_behavior=3,
            output_dir=str(tmp_path / "t_empty"), batch_size=2, num_workers=2,
            env_reward_overrides={"num_maps": 1},
        ),
        ego_f,
        other_custom,
    )
    ev_empty.run([4, 5])
    assert ev_empty.all_metrics == []

    # Hybrid-style planner (exposes _step_planners) falls back cleanly to _evaluate_map
    class _HybridStub(_CustomObsPlanner):
        def __init__(self, env, ego_idx, model, lb, ub):
            super().__init__(env, ego_idx, model, lb, ub)
            self._step_planners = []

    other_cv = lambda env, ac, ego_i: ConstantVelocityPlanner(
        env=env, agent_idx=ego_i, horizon=1, action_lb=ac.bounds[0], action_ub=ac.bounds[1]
    )
    ego_hyb = lambda env, ac, other, ego_i: _HybridStub(env, ego_i, shared_model, *ac.bounds)
    ev_hyb = Evaluator(
        EvaluatorConfig(
            split="testing", episode_length=15, goal_behavior=3,
            output_dir=str(tmp_path / "t_hyb"), batch_size=4, num_workers=2,
            env_reward_overrides={"num_maps": 1},
        ),
        ego_hyb,
        other_cv,
    )
    ev_hyb.run([0, 1, 2, 3])
    assert len(ev_hyb.all_metrics) == 4


def test_wavefront_discrete_actions_and_vram_guard(tmp_path: Path, monkeypatch):
    """Test discrete action space in run_batched and unshared nn.Module VRAM detection."""
    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True)
    for mid in range(4):
        _write_synthetic_map(split_dir / f"map_{mid:06d}.bin", unique_map_id=mid)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(tmp_path))

    class _DiscreteBatched(BatchPlanner):
        requires_observations = True
        requires_snapshots = False

        def plan_batch(self, current_step, active_mask, obs=None, snapshots=None):
            assert obs is not None and obs.shape[0] == active_mask.shape[0]
            # Neutral discrete action index = 3*13 + 6 = 45
            return np.full((active_mask.shape[0],), 45, dtype=np.int32)

    other_cv = lambda env, ac, ego_i: ConstantVelocityPlanner(
        env=env, agent_idx=ego_i, horizon=1, action_lb=ac.bounds[0], action_ub=ac.bounds[1]
    )
    ev = Evaluator(
        EvaluatorConfig(
            split="testing", episode_length=15, action_type="discrete", goal_behavior=3,
            output_dir=str(tmp_path / "disc"), batch_size=4, num_workers=2,
            env_reward_overrides={"num_maps": 1},
        ),
        None,
        other_cv,
    )
    ev.run_batched([0, 1, 2, 3], _DiscreteBatched())
    assert len(ev.all_metrics) == 4

    # Test VRAM unshared nn.Module guard
    class _Holder:
        def __init__(self, m):
            self.model = m

    m_shared = torch.nn.Linear(64, 64)
    assert _detect_unshared_torch_module_bytes(_Holder(m_shared), _Holder(m_shared)) == 0
    b_unshared = _detect_unshared_torch_module_bytes(_Holder(torch.nn.Linear(64, 64)), _Holder(torch.nn.Linear(64, 64)))
    assert b_unshared == (64 * 64 + 64) * 4

    # Test __main__ spawn guard
    def _f():
        pass

    _f.__module__ = "__main__"
    assert _is_factory_spawn_safe(_f) is False
    assert _is_factory_spawn_safe(test_wavefront_discrete_actions_and_vram_guard) is True


# ---------------------------------------------------------------------------
# 2. Drive(map_ids=..., skip_observations, skip_metrics=2), parallel vec_step, & my_get
# ---------------------------------------------------------------------------


def test_drive_map_ids_parallel_vec_step_skip_obs_and_skip_metrics2(tmp_path: Path):
    """Verify Drive(map_ids=...), duplicate map_ids, parallel vec_step parity, skip_obs, skip_metrics=2."""
    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True)
    for mid in range(6):
        _write_synthetic_map(split_dir / f"map_{mid:06d}.bin", unique_map_id=mid, short_goal=(mid % 2 == 0))

    # Duplicate map_ids allowed and loaded cleanly; test BOTH obs=ON (guards skip_metrics=2)
    # and true WOSAC obs=OFF + skip_metrics=2 (collision_behavior=0, offroad_behavior=0 in INI)
    mids = [0, 1, 2, 3, 0, 1]
    env1 = Drive(
        data_root=str(tmp_path), split="testing", map_ids=mids,
        episode_length=40, action_type="continuous", goal_behavior=3,
        collision_behavior=0, offroad_behavior=0, control_mode="control_wosac",
        num_workers=1, skip_observations=False, skip_metrics=0, report_interval=0,
    )
    env8 = Drive(
        data_root=str(tmp_path), split="testing", map_ids=mids,
        episode_length=40, action_type="continuous", goal_behavior=3,
        collision_behavior=0, offroad_behavior=0, control_mode="control_wosac",
        num_workers=4, skip_observations=False, skip_metrics=2, report_interval=0,
    )
    # Also test true WOSAC INI (collision_behavior=0, offroad_behavior=0) with skip_observations=True + skip_metrics=2
    wosac_ini = tmp_path / "wosac_test.ini"
    default_ini_path = Path(env1.ini_file)
    ini_txt = default_ini_path.read_text(encoding="utf-8")
    ini_txt = ini_txt.replace("collision_behavior = 2", "collision_behavior = 0").replace(
        "offroad_behavior = 2", "offroad_behavior = 0"
    )
    wosac_ini.write_text(ini_txt, encoding="utf-8")

    env_w_ref = Drive(
        data_root=str(tmp_path), split="testing", map_ids=mids, ini_file=str(wosac_ini),
        episode_length=40, action_type="continuous", goal_behavior=3,
        collision_behavior=0, offroad_behavior=0, control_mode="control_wosac",
        num_workers=1, skip_observations=False, skip_metrics=0, report_interval=0,
    )
    env_w_fast = Drive(
        data_root=str(tmp_path), split="testing", map_ids=mids, ini_file=str(wosac_ini),
        episode_length=40, action_type="continuous", goal_behavior=3,
        collision_behavior=0, offroad_behavior=0, control_mode="control_wosac",
        num_workers=4, skip_observations=True, skip_metrics=2, report_interval=0,
    )
    try:
        obs1, _ = env1.reset()
        obs8, _ = env8.reset()
        env_w_ref.reset()
        env_w_fast.reset()
        assert np.array_equal(obs1, obs8)
        assert env1.map_ids == mids and env8.map_ids == mids

        rng = np.random.default_rng(7)
        for _ in range(30):
            act = rng.uniform(-0.3, 0.3, size=(env1.num_agents, 2)).astype(np.float32)
            o1, _, _, _, i1 = env1.step(act)
            o8, _, _, _, i8 = env8.step(act)
            assert i1 == [] and i8 == []
            assert np.array_equal(o1, o8)
            s1 = env1.get_global_agent_state()
            s8 = env8.get_global_agent_state()
            for k in ("x", "y", "z", "heading", "id"):
                assert np.array_equal(s1[k], s8[k]), f"parallel vec_step diverged on {k}"

            env_w_ref.step(act)
            env_w_fast.step(act)
            sw1 = env_w_ref.get_global_agent_state()
            sw2 = env_w_fast.get_global_agent_state()
            for k in ("x", "y", "z", "heading", "id"):
                assert np.array_equal(sw1[k], sw2[k]), f"WOSAC skip_metrics=2 + skip_obs diverged on {k}"
    finally:
        env1.close()
        env1.close()  # Idempotent close must not crash
        env8.close()
        env_w_ref.close()
        env_w_fast.close()

    # skip_observations=True allocates 0-byte obs buffer and rejects enabling observations
    env_no_obs = Drive(
        data_root=str(tmp_path), split="testing", map_ids=[0, 1, 2, 3],
        episode_length=20, action_type="continuous", goal_behavior=3,
        control_mode="control_evaluation", num_workers=2, skip_observations=True,
    )
    try:
        assert env_no_obs.observations.shape == (env_no_obs.num_agents, 0)
        env_no_obs.reset()
        env_no_obs.step(np.zeros((env_no_obs.num_agents, 2), dtype=np.float32))
        with pytest.raises(ValueError, match="no observation buffer allocated"):
            env_no_obs.set_skip_observations(False)
    finally:
        env_no_obs.close()

    # Validation edge cases
    with pytest.raises(ValueError, match="non-empty"):
        Drive(data_root=str(tmp_path), split="testing", map_ids=[])
    with pytest.raises(ValueError, match="ego_entity_indices length"):
        Drive(data_root=str(tmp_path), split="testing", map_ids=[0, 1], ego_entity_indices=[0])


def test_my_get_cached_parity_and_mutation_isolation(tmp_path: Path):
    """Verify env.get_state() LRU cache is bit-exact across calls and fully mutation-isolated."""
    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True)
    _write_synthetic_map(split_dir / "map_000000.bin", unique_map_id=0)

    env = Drive(
        data_root=str(tmp_path), split="testing", map_id=0, num_maps=1,
        action_type="continuous", control_mode="control_evaluation",
    )
    try:
        env.reset()
        st1 = env.get_state()[0]
        st2 = env.get_state()[0]
        assert st1 == st2

        # Mutate dynamic object field, dynamic object traj list, and static road traj list
        orig_x = st2["entities"][0]["x"]
        orig_tx0 = st2["entities"][0]["traj_x"][0]
        road_idx = next(i for i, e in enumerate(st2["entities"]) if e["type"] == 4)
        orig_rtx0 = st2["entities"][road_idx]["traj_x"][0]

        st1["entities"][0]["x"] = -99999.0
        st1["entities"][0]["traj_x"][0] = -88888.0
        st1["entities"][road_idx]["x"] = -77777.0
        st1["entities"][road_idx]["traj_x"][0] = -66666.0
        st1["entities"][road_idx]["traj_x"].append(12345.0)

        st3 = env.get_state()[0]
        assert st3["entities"][0]["x"] == orig_x
        assert st3["entities"][0]["traj_x"][0] == orig_tx0
        assert st3["entities"][road_idx]["x"] == 0.0
        assert st3["entities"][road_idx]["traj_x"][0] == orig_rtx0
        assert len(st3["entities"][road_idx]["traj_x"]) == len(st2["entities"][road_idx]["traj_x"])
        assert st3 == st2
    finally:
        env.close()


def test_compact_batch_snapshots_roadgraphs_and_wosac_recorder(tmp_path: Path):
    """Verify get_batch_agent_snapshots, get_batch_roadgraphs, and vec_record_global_agent_state_step."""
    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True)
    for mid in range(4):
        _write_synthetic_map(split_dir / f"map_{mid:06d}.bin", unique_map_id=mid)

    env = Drive(
        data_root=str(tmp_path), split="testing", map_ids=[0, 1, 2, 3],
        episode_length=30, action_type="continuous", control_mode="control_evaluation",
        num_workers=4, skip_observations=True,
    )
    try:
        env.reset()
        snaps = env.get_batch_agent_snapshots(include_world_means=True)
        rg = env.get_batch_roadgraphs()
        states = env.get_state()

        for i in range(4):
            st = states[i]
            act = st["active_agent_indices"]
            assert snaps["counts"][i] == len(act)
            ego_ent = st["entities"][act[0]]
            assert snaps["ego_goals"][i, 0] == pytest.approx(ego_ent["goal_position_x"])
            assert snaps["ego_goals"][i, 1] == pytest.approx(ego_ent["goal_position_y"])
            for a, ent_idx in enumerate(act):
                e = st["entities"][ent_idx]
                row = snaps["agents"][i, a]
                assert row[0] == pytest.approx(e["x"])
                assert row[1] == pytest.approx(e["y"])
                assert row[2] == pytest.approx(e["vx"])
                assert row[3] == pytest.approx(e["vy"])
                assert row[4] == pytest.approx(e["heading"])
                assert row[5] == pytest.approx(e["length"])
                assert row[6] == pytest.approx(e["width"])
                assert int(row[7]) == int(e["type"])

            # Verify roadgraphs include lanes (4), road_edges (6), and crosswalks (8)
            p0, p1 = int(rg["env_poly_offsets"][i]), int(rg["env_poly_offsets"][i + 1])
            types_i = set(int(t) for t in rg["types"][p0:p1])
            assert {4, 6, 8}.issubset(types_i)
            pt0, pt1 = int(rg["env_point_offsets"][i]), int(rg["env_point_offsets"][i + 1])
            assert int(rg["lengths"][p0:p1].sum()) == (pt1 - pt0)

        # Verify vec_record_global_agent_state_step parity + bounds checks
        N, R, T = env.num_agents, 2, 5
        ox = np.zeros((N, R, T), dtype=np.float32)
        oy = np.zeros((N, R, T), dtype=np.float32)
        oz = np.zeros((N, R, T), dtype=np.float32)
        oh = np.zeros((N, R, T), dtype=np.float32)
        oid = np.zeros((N,), dtype=np.int32)
        binding.vec_record_global_agent_state_step(env.c_envs, 1, 3, ox, oy, oz, oh, oid)
        ref = env.get_global_agent_state()
        assert np.array_equal(ox[:, 1, 3], ref["x"])
        assert np.array_equal(oy[:, 1, 3], ref["y"])
        assert np.array_equal(oz[:, 1, 3], ref["z"])
        assert np.array_equal(oh[:, 1, 3], ref["heading"])
        assert np.array_equal(oid, ref["id"])

        with pytest.raises(IndexError):
            binding.vec_record_global_agent_state_step(env.c_envs, 2, 0, ox, oy, oz, oh, None)
        with pytest.raises(IndexError):
            binding.vec_record_global_agent_state_step(env.c_envs, 0, 5, ox, oy, oz, oh, None)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 3. Hardware-Adaptive Batch Sizing & Config Validation
# ---------------------------------------------------------------------------


def _make_hw(phys_cores: int, avail_gib: float, gpus: int = 0) -> HardwareProfile:
    gpu_tuple = tuple(
        GpuInfo(
            index=i,
            physical_index=i,
            name="TestGPU",
            total_vram_bytes=24 * 1024**3,
            free_vram_bytes=20 * 1024**3,
        )
        for i in range(gpus)
    )
    ram_bytes = int(avail_gib * 1024**3)
    return HardwareProfile(
        logical_cpus=phys_cores * 2,
        physical_cores=phys_cores,
        cgroup_cpu_quota=None,
        effective_physical_cores=phys_cores,
        host_ram_total_bytes=ram_bytes * 2,
        host_ram_available_bytes=ram_bytes,
        cgroup_ram_limit_bytes=None,
        cgroup_ram_current_bytes=None,
        effective_ram_available_bytes=ram_bytes,
        gpus=gpu_tuple,
    )


def test_resolve_eval_batch_size_hardware_tiers_and_overrides():
    """Verify resolve_eval_batch_size scales safely with RAM/cores and respects manual overrides."""
    # Manual override always wins
    assert resolve_eval_batch_size(1, num_maps=100, hw=_make_hw(72, 256)) == 1
    assert resolve_eval_batch_size(37, num_maps=10, hw=_make_hw(4, 2)) == 37
    assert resolve_eval_batch_size("16", num_maps=100, hw=_make_hw(72, 256)) == 16

    # Auto scales across hardware tiers
    tiny = resolve_eval_batch_size("auto", num_maps=500, skip_observations=False, hw=_make_hw(2, 0.5))
    laptop = resolve_eval_batch_size("auto", num_maps=500, skip_observations=False, hw=_make_hw(8, 16))
    server = resolve_eval_batch_size("auto", num_maps=500, skip_observations=False, hw=_make_hw(72, 256))
    assert 1 <= tiny < laptop <= server <= 128
    assert server == 128
    # Small num_maps clamps auto batch size
    assert resolve_eval_batch_size("auto", num_maps=7, hw=_make_hw(72, 256)) == 7

    # Invalid inputs raise ValueError
    for bad in (0, -4, True, "invalid"):
        with pytest.raises(ValueError):
            resolve_eval_batch_size(bad)
        with pytest.raises(ValueError):
            EvaluatorConfig(batch_size=bad)

    assert EvaluatorConfig(batch_size="auto").batch_size == "auto"
    assert EvaluatorConfig(batch_size="32").batch_size == 32
    assert EvaluatorConfig(batch_size=64).batch_size == 64


# ---------------------------------------------------------------------------
# 4. WOSAC Custom Policy Rollouts & Persistent C Thread Pool Fork Safety
# ---------------------------------------------------------------------------


def test_wosac_custom_policy_rollout_bitexact_parity_and_restore(tmp_path: Path):
    """collect_custom_policy_rollouts (obs=ON & obs=OFF) matches naive single-threaded rollouts bit-for-bit."""
    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True)
    for mid in range(4):
        _write_synthetic_map(split_dir / f"map_{mid:06d}.bin", unique_map_id=mid, short_goal=(mid % 2 == 0))

    env_ref = Drive(
        data_root=str(tmp_path), split="testing", map_ids=[0, 1, 2, 3],
        episode_length=35, init_steps=5, action_type="continuous",
        goal_behavior=3, collision_behavior=0, offroad_behavior=0,
        control_mode="control_wosac", num_workers=1,
    )
    env_fast = Drive(
        data_root=str(tmp_path), split="testing", map_ids=[0, 1, 2, 3],
        episode_length=35, init_steps=5, action_type="continuous",
        goal_behavior=3, collision_behavior=0, offroad_behavior=0,
        control_mode="control_wosac", num_workers=4,
    )
    try:
        R, T = 3, 25
        # Reference naive rollout
        obs, _ = env_ref.reset()
        N = env_ref.num_agents
        ref_sim = {
            k: np.zeros((N, R, T), dtype=np.int32 if k == "id" else np.float32)
            for k in ("x", "y", "z", "heading", "id")
        }
        for r in range(R):
            if r > 0:
                obs, _ = env_ref.reset()
            for t in range(T):
                st = env_ref.get_global_agent_state()
                for k in ref_sim:
                    ref_sim[k][:, r, t] = st[k]
                acts = np.zeros((N, 2), dtype=np.float32)
                acts[:, 0] = 0.15 * ((r + 1) / 3.0)
                obs, _, _, _, _ = env_ref.step(acts)

        # Fast collect_custom_policy_rollouts with obs=OFF (state-based custom policy)
        rollout_counter = [-1]

        def custom_policy(step_idx, e, o):
            assert o is None
            acts = np.zeros((e.num_agents, 2), dtype=np.float32)
            acts[:, 0] = 0.15 * ((rollout_counter[0] + 1) / 3.0)
            return acts

        def _reset():
            rollout_counter[0] += 1

        custom_policy.reset = _reset
        custom_policy.requires_observations = False

        saved_ri = env_fast.report_interval
        _, fast_sim, _, _, _ = collect_custom_policy_rollouts(env_fast, custom_policy, num_rollouts=R, sim_steps=T)
        assert env_fast.report_interval == saved_ri
        for k in ref_sim:
            assert np.array_equal(fast_sim[k], ref_sim[k]), f"WOSAC custom rollout diverged on {k}"

        # Also test WOSACEvaluator.collect_simulated_trajectories restores env state on error
        wosac_ev = WOSACEvaluator({"eval": {"wosac_init_steps": 5, "wosac_num_rollouts": 2}, "train": {"device": "cpu"}})

        class _BoomPolicy:
            requires_observations = False
            hidden_size = 8

            def forward_eval(self, ob, st):
                raise RuntimeError("boom")

        with pytest.raises(RuntimeError, match="boom"):
            wosac_ev.collect_simulated_trajectories(
                {"train": {"device": "cpu", "use_rnn": False}},
                env_fast,
                _BoomPolicy(),
            )
        assert env_fast.report_interval == saved_ri
    finally:
        env_ref.close()
        env_fast.close()


def test_persistent_c_thread_pool_fork_safety(tmp_path: Path):
    """Verify os.fork() after exercising the persistent C thread pool works cleanly in child."""
    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True)
    for mid in range(6):
        _write_synthetic_map(split_dir / f"map_{mid:06d}.bin", unique_map_id=mid)

    # Exercise persistent pool in parent
    env = Drive(
        data_root=str(tmp_path), split="testing", map_ids=list(range(6)),
        episode_length=15, action_type="continuous", control_mode="control_evaluation",
        num_workers=4, skip_observations=True,
    )
    env.reset()
    env.step(np.zeros((env.num_agents, 2), dtype=np.float32))
    env.close()

    pid = os.fork()
    if pid == 0:
        try:
            child_env = Drive(
                data_root=str(tmp_path), split="testing", map_ids=list(range(6)),
                episode_length=15, action_type="continuous", control_mode="control_evaluation",
                num_workers=4, skip_observations=True,
            )
            child_env.reset()
            child_env.step(np.zeros((child_env.num_agents, 2), dtype=np.float32))
            child_env.close()
            os._exit(0)
        except BaseException:
            os._exit(1)
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0


# ---------------------------------------------------------------------------
# 5. Hostile Edge-Case & Regression Tests (Concurrency, Solo Chunks, Exceptions,
#    Discrete Neutral/Bounds, Nested VRAM Guard, Expert Traffic, WOSAC obs=ON)
# ---------------------------------------------------------------------------


def test_wavefront_and_batched_solo_agent_chunk0_custom_traffic(tmp_path: Path, monkeypatch):
    """Chunk 0 with solo-agent maps must not latch skip_obs=True for Chunk 1 custom obs traffic."""
    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True)
    for mid in (0, 1):
        _write_synthetic_map(split_dir / f"map_{mid:06d}.bin", unique_map_id=mid, num_moving=1, num_stationary=0)
    for mid in (2, 3):
        _write_synthetic_map(split_dir / f"map_{mid:06d}.bin", unique_map_id=mid, num_moving=4, num_stationary=1)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(tmp_path))

    class _NoObsSimple(BasePlanner):
        requires_observations = False

        def __init__(self, lb, ub):
            super().__init__(1, 2, lb, ub)

        @property
        def population_size(self):
            return 1

        def plot(self, ax, state, axis_limits=None):
            pass

        def plan(self, current_step=0, obs=None, extract_trajectories=False):
            return np.array([0.1, 0.0], dtype=np.float32)

    class _NoObsBatchSimple(BatchPlanner):
        requires_observations = False
        requires_snapshots = False

        def plan_batch(self, current_step, active_mask, obs=None, snapshots=None):
            out = np.zeros((active_mask.shape[0], 2), dtype=np.float32)
            out[:, 0] = 0.1
            return out

    ego_f = lambda env, ac, other, ego_i: _NoObsSimple(*ac.bounds)
    other_f = lambda env, ac, ego_i: _CustomTrafficObsPlanner(*ac.bounds)

    ev_seq = Evaluator(
        EvaluatorConfig(
            split="testing", episode_length=15, goal_behavior=3,
            output_dir=str(tmp_path / "solo_seq"), batch_size=1, num_workers=1,
            env_reward_overrides={"num_maps": 1},
        ),
        ego_f,
        other_f,
    )
    ev_seq.run([0, 1, 2, 3])

    ev_wf = Evaluator(
        EvaluatorConfig(
            split="testing", episode_length=15, goal_behavior=3,
            output_dir=str(tmp_path / "solo_wf"), batch_size=2, num_workers=2,
            env_reward_overrides={"num_maps": 1},
        ),
        ego_f,
        other_f,
    )
    ev_wf.run([0, 1, 2, 3])
    _assert_metrics_bitexact(ev_seq.all_metrics, ev_wf.all_metrics)

    ev_bat = Evaluator(
        EvaluatorConfig(
            split="testing", episode_length=15, goal_behavior=3,
            output_dir=str(tmp_path / "solo_bat"), batch_size=2, num_workers=2,
            env_reward_overrides={"num_maps": 1},
        ),
        None,
        other_f,
    )
    ev_bat.run_batched([0, 1, 2, 3], _NoObsBatchSimple())
    _assert_metrics_bitexact(ev_seq.all_metrics, ev_bat.all_metrics)


def test_wavefront_per_map_exception_isolation_and_cleanup(tmp_path: Path, monkeypatch):
    """Per-map factory/plan/close exceptions skip only failing maps and preserve cleanup."""
    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True)
    for mid in range(4):
        _write_synthetic_map(split_dir / f"map_{mid:06d}.bin", unique_map_id=mid)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(tmp_path))

    class _FlakyPlanner(_CustomObsPlanner):
        def __init__(self, env, ego_idx, lb, ub):
            super().__init__(env, ego_idx, object(), lb, ub)
            self._map_id = env.map_id

        def plan(self, current_step=0, obs=None, extract_trajectories=False):
            if self._map_id == 2 and current_step == 3:
                raise RuntimeError("plan boom on map 2")
            return super().plan(current_step=current_step, obs=obs, extract_trajectories=extract_trajectories)

        def close(self):
            if self._map_id == 0:
                raise RuntimeError("close boom on map 0")

    def ego_flaky(env, ac, other, ego_i):
        if env.map_id == 1:
            raise RuntimeError("factory boom on map 1")
        return _FlakyPlanner(env, ego_i, *ac.bounds)

    other_cv = lambda env, ac, ego_i: ConstantVelocityPlanner(env, ego_i, 1, *ac.bounds)

    ev_seq = Evaluator(
        EvaluatorConfig(
            split="testing", episode_length=15, goal_behavior=3,
            output_dir=str(tmp_path / "flaky_seq"), batch_size=1, num_workers=1,
            env_reward_overrides={"num_maps": 1},
        ),
        ego_flaky,
        other_cv,
    )
    ev_seq.run([0, 1, 2, 3])

    ev_wf = Evaluator(
        EvaluatorConfig(
            split="testing", episode_length=15, goal_behavior=3,
            output_dir=str(tmp_path / "flaky_wf"), batch_size=4, num_workers=2,
            env_reward_overrides={"num_maps": 1},
        ),
        ego_flaky,
        other_cv,
    )
    ev_wf.run([0, 1, 2, 3])
    # Map 0 succeeds in wavefront (close() error isolated), map 1 & 2 skipped, map 3 succeeds
    assert [m.map_id for m in ev_wf.all_metrics] == [0, 3]
    # Map 3 matches sequential bit-for-bit
    seq_by_id = {m.map_id: m for m in ev_seq.all_metrics}
    wf_by_id = {m.map_id: m for m in ev_wf.all_metrics}
    assert 3 in seq_by_id
    _assert_metrics_bitexact([seq_by_id[3]], [wf_by_id[3]])

    # Verify run_batched invokes close_batch() even when plan_batch() raises
    class _BoomBatch(BatchPlanner):
        requires_observations = False
        requires_snapshots = False

        def __init__(self):
            self.closed = 0

        def plan_batch(self, current_step, active_mask, obs=None, snapshots=None):
            raise RuntimeError("batch plan boom")

        def close_batch(self):
            self.closed += 1

    bb = _BoomBatch()
    ev_bb = Evaluator(
        EvaluatorConfig(
            split="testing", episode_length=10, goal_behavior=3,
            output_dir=str(tmp_path / "flaky_bb"), batch_size=4, num_workers=2,
            env_reward_overrides={"num_maps": 1},
        ),
        None,
        other_cv,
    )
    with pytest.raises(RuntimeError, match="batch plan boom"):
        ev_bb.run_batched([0, 1], bb)
    assert bb.closed == 1


def test_discrete_neutral_traffic_and_oob_action_validation(tmp_path: Path, monkeypatch):
    """Discrete mode initializes CV non-ego actions to neutral (45) and rejects OOB indices."""
    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True)
    for mid in range(4):
        _write_synthetic_map(split_dir / f"map_{mid:06d}.bin", unique_map_id=mid, num_moving=3, num_stationary=0)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(tmp_path))

    class _DiscNeutralBatch(BatchPlanner):
        requires_observations = False
        requires_snapshots = True

        def __init__(self):
            self.agent1_states: list[np.ndarray] = []

        def plan_batch(self, current_step, active_mask, obs=None, snapshots=None):
            if current_step in (0, 5):
                self.agent1_states.append(snapshots["agents"][0, 1, 0:5].copy())
            return np.full((active_mask.shape[0],), 45, dtype=np.int32)

    other_cv = lambda env, ac, ego_i: ConstantVelocityPlanner(env, ego_i, 1, *ac.bounds)
    bp = _DiscNeutralBatch()
    ev = Evaluator(
        EvaluatorConfig(
            split="testing", episode_length=10, action_type="discrete", goal_behavior=3,
            output_dir=str(tmp_path / "disc_neut"), batch_size=4, num_workers=2,
            env_reward_overrides={"num_maps": 1},
        ),
        None,
        other_cv,
    )
    ev.run_batched([0, 1, 2, 3], bp)
    # Non-ego CV agent1 must keep constant vx (~5.3), vy == 0, heading == 0 (NOT brake/left-turn!)
    s0, s5 = bp.agent1_states[0], bp.agent1_states[1]
    assert abs(float(s5[2]) - float(s0[2])) < 1e-4
    assert abs(float(s5[3])) < 1e-5
    assert abs(float(s5[4])) < 1e-5

    # Out-of-bounds discrete ego action must raise ValueError cleanly instead of C OOB read
    class _DiscOobBatch(BatchPlanner):
        requires_observations = False
        requires_snapshots = False

        def plan_batch(self, current_step, active_mask, obs=None, snapshots=None):
            return np.full((active_mask.shape[0],), 999, dtype=np.int32)

    ev_oob = Evaluator(
        EvaluatorConfig(
            split="testing", episode_length=5, action_type="discrete", goal_behavior=3,
            output_dir=str(tmp_path / "disc_oob"), batch_size=2, num_workers=2,
            env_reward_overrides={"num_maps": 1},
        ),
        None,
        other_cv,
    )
    with pytest.raises(ValueError, match="out of valid range"):
        ev_oob.run_batched([0, 1], _DiscOobBatch())


def test_unshared_nested_and_traffic_torch_module_vram_guard_and_pdm_fallback(tmp_path: Path, monkeypatch):
    """Verify recursive unshared nn.Module detection, traffic VRAM guard, and PDM lambda fallback."""
    from pufferlib.planning.pdm import PDMConfig, PDMPlanner

    class _Runner:
        def __init__(self, m):
            self.model = m

    class _Wrapper:
        def __init__(self, r):
            self.runner = r

    shared_runner = _Runner(torch.nn.Linear(256, 256))
    assert _detect_unshared_torch_module_bytes(_Wrapper(shared_runner), _Wrapper(shared_runner)) == 0
    unshared_bytes = _detect_unshared_torch_module_bytes(
        _Wrapper(_Runner(torch.nn.Linear(256, 256))),
        _Wrapper(_Runner(torch.nn.Linear(256, 256))),
    )
    assert unshared_bytes == (256 * 256 + 256) * 4

    # Custom lambda returning PDMPlanner falls back cleanly to _evaluate_map (vec_eval_episode_pdm)
    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True)
    for mid in range(4):
        _write_synthetic_map(split_dir / f"map_{mid:06d}.bin", unique_map_id=mid)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(tmp_path))

    pdm_cfg = PDMConfig(horizon=10, episode_length=20)
    ego_pdm = lambda env, ac, other, ego_i: PDMPlanner(env, ego_i, ac.bounds[0], ac.bounds[1], pdm_cfg)
    other_cv = lambda env, ac, ego_i: ConstantVelocityPlanner(env, ego_i, 1, *ac.bounds)

    ev_seq = Evaluator(
        EvaluatorConfig(
            split="testing", episode_length=20, goal_behavior=3,
            output_dir=str(tmp_path / "pdm_seq"), batch_size=1, num_workers=1,
            env_reward_overrides={"num_maps": 1},
        ),
        ego_pdm,
        other_cv,
    )
    ev_seq.run([0, 1, 2, 3])

    ev_wf = Evaluator(
        EvaluatorConfig(
            split="testing", episode_length=20, goal_behavior=3,
            output_dir=str(tmp_path / "pdm_wf"), batch_size=4, num_workers=2,
            env_reward_overrides={"num_maps": 1},
        ),
        ego_pdm,
        other_cv,
    )
    ev_wf.run([0, 1, 2, 3])
    _assert_metrics_bitexact(ev_seq.all_metrics, ev_wf.all_metrics)


def test_expert_traffic_wavefront_and_batched_bitexact_parity(tmp_path: Path, monkeypatch):
    """Verify ExpertPlanner C-native traffic matches single-map Evaluator bit-for-bit."""
    from pufferlib.planning.expert import ExpertPlanner

    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True)
    for mid in range(4):
        _write_synthetic_map(split_dir / f"map_{mid:06d}.bin", unique_map_id=mid)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(tmp_path))

    shared_model = object()
    ego_state = lambda env, ac, other, ego_i: _CustomStateNoObsPlanner(env, ego_i, shared_model, *ac.bounds)
    other_exp = lambda env, ac, ego_i: ExpertPlanner(env, ego_i, ac.bounds[0], ac.bounds[1])

    ev_seq = Evaluator(
        EvaluatorConfig(
            split="testing", episode_length=25, goal_behavior=3,
            output_dir=str(tmp_path / "exp_seq"), batch_size=1, num_workers=1,
            env_reward_overrides={"num_maps": 1},
        ),
        ego_state,
        other_exp,
    )
    ev_seq.run([0, 1, 2, 3])

    ev_wf = Evaluator(
        EvaluatorConfig(
            split="testing", episode_length=25, goal_behavior=3,
            output_dir=str(tmp_path / "exp_wf"), batch_size=2, num_workers=2,
            env_reward_overrides={"num_maps": 1},
        ),
        ego_state,
        other_exp,
    )
    ev_wf.run([0, 1, 2, 3])
    _assert_metrics_bitexact(ev_seq.all_metrics, ev_wf.all_metrics)

    bp = _CustomBatchedStatePlanner()
    ev_bat = Evaluator(
        EvaluatorConfig(
            split="testing", episode_length=25, goal_behavior=3,
            output_dir=str(tmp_path / "exp_bat"), batch_size=2, num_workers=2,
            env_reward_overrides={"num_maps": 1},
        ),
        None,
        other_exp,
    )
    ev_bat.run_batched([0, 1, 2, 3], bp)
    _assert_metrics_bitexact(ev_seq.all_metrics, ev_bat.all_metrics)
    assert bp.seen_obs_sizes[1] == 0


def test_my_get_two_touch_cache_and_repeated_mutation_isolation(tmp_path: Path):
    """Verify my_get() 1st (uncached), 2nd (promoted), and 3rd (cache hit) calls are bit-exact & isolated."""
    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True)
    _write_synthetic_map(split_dir / "map_000000.bin", unique_map_id=0)

    env = Drive(
        data_root=str(tmp_path), split="testing", map_id=0, num_maps=1,
        action_type="continuous", control_mode="control_evaluation",
    )
    try:
        env.reset()
        st1 = env.get_state()[0]  # 1st touch: direct uncached build
        st2 = env.get_state()[0]  # 2nd touch: promoted into 32-slot LRU cache
        st3 = env.get_state()[0]  # 3rd touch: LRU cache hit
        assert st1 == st2 == st3

        road_idx = next(i for i, e in enumerate(st3["entities"]) if e["type"] == 4)
        st2["entities"][0]["traj_x"][0] = -77777.0
        st2["entities"][road_idx]["traj_x"][0] = -88888.0
        st3["entities"][road_idx]["traj_y"].append(99999.0)

        st4 = env.get_state()[0]
        assert st4 == st1
    finally:
        env.close()


def test_wosac_skip_metrics2_obs_on_bitexact_parity(tmp_path: Path):
    """WOSAC obs=ON with skip_metrics=2 matches skip_metrics=0 bit-for-bit on obs (incl. obs[5]) & trajectories."""
    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True)
    for mid in range(4):
        _write_synthetic_map(
            split_dir / f"map_{mid:06d}.bin",
            unique_map_id=mid,
            short_goal=(mid % 2 == 0),
            force_collision=(mid in (1, 3)),
        )

    base_env = Drive(data_root=str(tmp_path), split="testing", map_id=0, num_maps=1, control_mode="control_wosac")
    wosac_ini = tmp_path / "wosac_obs_on.ini"
    ini_txt = Path(base_env.ini_file).read_text(encoding="utf-8")
    ini_txt = ini_txt.replace("collision_behavior = 2", "collision_behavior = 0").replace(
        "offroad_behavior = 2", "offroad_behavior = 0"
    )
    wosac_ini.write_text(ini_txt, encoding="utf-8")
    base_env.close()

    env_ref = Drive(
        data_root=str(tmp_path), split="testing", map_ids=[0, 1, 2, 3], ini_file=str(wosac_ini),
        episode_length=35, action_type="continuous", goal_behavior=3,
        collision_behavior=0, offroad_behavior=0, control_mode="control_wosac",
        num_workers=1, skip_observations=False, skip_metrics=0, report_interval=0,
    )
    env_fast = Drive(
        data_root=str(tmp_path), split="testing", map_ids=[0, 1, 2, 3], ini_file=str(wosac_ini),
        episode_length=35, action_type="continuous", goal_behavior=3,
        collision_behavior=0, offroad_behavior=0, control_mode="control_wosac",
        num_workers=4, skip_observations=False, skip_metrics=2, report_interval=0,
    )
    try:
        o_ref, _ = env_ref.reset()
        o_fast, _ = env_fast.reset()
        assert np.array_equal(o_ref, o_fast)
        saw_collision_obs_bit = False
        # Drive aggressively with steering so both vehicle collisions and offroad events trigger obs[5]==1
        acts = np.zeros((env_ref.num_agents, 2), dtype=np.float32)
        acts[:, 0] = 0.8
        acts[::2, 1] = 0.25
        for _ in range(30):
            o_ref, _, d_ref, t_ref, _ = env_ref.step(acts)
            o_fast, _, d_fast, t_fast, _ = env_fast.step(acts)
            if (o_ref[:, 5] > 0.5).any():
                saw_collision_obs_bit = True
            assert np.array_equal(o_ref, o_fast), "WOSAC skip_metrics=2 obs=ON diverged in observations!"
            assert np.array_equal(d_ref, d_fast)
            assert np.array_equal(t_ref, t_fast)
            s_ref = env_ref.get_global_agent_state()
            s_fast = env_fast.get_global_agent_state()
            for k in ("x", "y", "z", "heading", "id"):
                assert np.array_equal(s_ref[k], s_fast[k]), f"WOSAC obs=ON diverged on {k}"
        assert saw_collision_obs_bit, "Expected at least one collision/offroad obs[5]==1 event"
    finally:
        env_ref.close()
        env_fast.close()


def test_persistent_c_thread_pool_varying_workers_stress(tmp_path: Path):
    """Alternating large and small worker counts on persistent C pool preserves exact determinism."""
    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True)
    for mid in range(16):
        _write_synthetic_map(split_dir / f"map_{mid:06d}.bin", unique_map_id=mid)

    env_ref = Drive(
        data_root=str(tmp_path), split="testing", map_ids=list(range(16)),
        episode_length=30, action_type="continuous", control_mode="control_evaluation",
        num_workers=1, skip_observations=True, report_interval=0,
    )
    env_big = Drive(
        data_root=str(tmp_path), split="testing", map_ids=list(range(16)),
        episode_length=30, action_type="continuous", control_mode="control_evaluation",
        num_workers=16, skip_observations=True, report_interval=0,
    )
    env_small = Drive(
        data_root=str(tmp_path), split="testing", map_ids=list(range(4)),
        episode_length=30, action_type="continuous", control_mode="control_evaluation",
        num_workers=4, skip_observations=True, report_interval=0,
    )
    try:
        env_ref.reset()
        env_big.reset()
        env_small.reset()
        act_big = np.full((env_big.num_agents, 2), 0.15, dtype=np.float32)
        act_small = np.full((env_small.num_agents, 2), 0.15, dtype=np.float32)
        for _ in range(25):
            env_ref.step(act_big)
            env_big.step(act_big)
            env_small.step(act_small)
            env_small.step(act_small)
        s_ref = env_ref.get_global_agent_state()
        s_big = env_big.get_global_agent_state()
        for k in ("x", "y", "heading"):
            assert np.array_equal(s_ref[k], s_big[k])
    finally:
        env_ref.close()
        env_big.close()
        env_small.close()
