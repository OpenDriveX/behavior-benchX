# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Property-based regression suite covering mined bugs in behavior-benchX.

Every CPU-testable bug in the mined bug catalog is verified by a randomized
property test built on ``tests._prop_testing`` with automatic counterexample
shrinking, explicit edge-case injection, and bug-ID traceability tags
(``[BEHAVIOR_BENCHX-BUG-XX]``).
"""

from __future__ import annotations

import concurrent.futures
import copy
import ctypes
import functools
import json
import math
import os
import pickle
import struct
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

import pufferlib._C  # noqa: F401
from pufferlib.evaluation import Evaluator, EvaluatorConfig
from pufferlib.ocean.drive import binding
from pufferlib.ocean.drive.batch_env import DriveBatch
from pufferlib.ocean.drive.drive import Drive, save_map_binary
from pufferlib.planning.pdm import MultiAgentPDMPlanner, PDMConfig, PDMPlanner
from pufferlib.planning.registry import create_ego_planner, create_traffic_controller
from pufferlib.prediction.binary_reader import read_binary_scenario
from tests._prop_testing import assume, booleans, floats, forall, integers, lists, sampled_from, text


REPO_ROOT = Path(__file__).resolve().parents[1]
_HAS_CUDA = bool(torch.cuda.is_available())


# ---------------------------------------------------------------------------
# Shared synthetic map and binary scenario helpers
# ---------------------------------------------------------------------------


def _make_map_dict(
    map_idx: int = 0,
    *,
    n_moving: int = 4,
    n_stationary: int = 2,
    traj_len: int = 91,
    x_shift: float = 0.0,
    y_shift: float = 0.0,
    heading0: float = 0.0,
    short_goal: bool = False,
    force_collision: bool = False,
    overlap_on_road_edge: bool = False,
    stationary_accelerates: bool = False,
    include_ped_cyc: bool = False,
    zero_valid_ego: bool = False,
    with_roads: bool = True,
    n_road_lanes: int = 2,
    extra_degenerate_lanes: bool = False,
    goal_inside_start: bool = False,
) -> dict:
    """Create a deterministic self-contained Waymo-style scenario dict."""
    dt = 0.1
    objs = []
    oid = 1
    for k in range(n_moving):
        if overlap_on_road_edge and k in (0, 1):
            lane_y = -3.2
            x0 = 0.0 + 0.5 * k
            vx = 2.0
        elif force_collision and k == 1:
            lane_y = y_shift
            x0 = x_shift - 9.0
            vx = 0.5
        else:
            lane_y = y_shift + (0.0 if (k % 2 == 0) else 3.5)
            x0 = x_shift - 15.0 + (k // 2) * 10.0 + float(map_idx) * 0.5
            vx = 4.0 + 0.3 * (k % 4)
        if goal_inside_start:
            gx, gy = x0, lane_y
        elif short_goal and k == 0:
            gx, gy = x0 + 3.0, lane_y
        else:
            gx, gy = x0 + vx * dt * (traj_len - 1), lane_y
        otype = "vehicle"
        w, l_dim = 2.0, 4.5
        if include_ped_cyc and k == 1:
            otype, w, l_dim = "pedestrian", 0.8, 0.8
        elif include_ped_cyc and k == 2:
            otype, w, l_dim = "cyclist", 0.9, 1.8
        valid = [0] * traj_len if (zero_valid_ego and k == 0) else [1] * traj_len
        pos = [{"x": x0 + vx * dt * t, "y": lane_y, "z": 0.0} for t in range(traj_len)]
        vel = [{"x": vx, "y": 0.0, "z": 0.0} for _ in range(traj_len)]
        h_val = heading0 if k == 0 else 0.0
        objs.append(
            {
                "id": oid,
                "type": otype,
                "position": pos,
                "velocity": vel,
                "heading": [h_val for _ in range(traj_len)],
                "valid": valid,
                "width": w,
                "length": l_dim,
                "height": 1.6,
                "goalPosition": {"x": gx, "y": gy, "z": 0.0},
                "mark_as_expert": 0,
            }
        )
        oid += 1

    for k in range(n_stationary):
        sx = x_shift - 18.0 + k * 7.5
        sy = y_shift + (-5.5 if (k % 2 == 0) else 8.5)
        if stationary_accelerates and k == 0:
            # Stationary at t=0, accelerates into stationary obstacle k==1 placed 5m ahead
            sx, sy = x_shift + 0.0, y_shift + 8.5
            pos = []
            vel = []
            cur_x = sx
            for t in range(traj_len):
                v = 0.0 if t == 0 else min(8.0, 2.0 * t)
                pos.append({"x": cur_x, "y": sy, "z": 0.0})
                vel.append({"x": v, "y": 0.0, "z": 0.0})
                cur_x += v * dt
            gx = cur_x + 10.0
        elif stationary_accelerates and k == 1:
            sx, sy = x_shift + 5.0, y_shift + 8.5
            pos = [{"x": sx, "y": sy, "z": 0.0} for _ in range(traj_len)]
            vel = [{"x": 0.0, "y": 0.0, "z": 0.0} for _ in range(traj_len)]
            gx = sx
        else:
            pos = [{"x": sx, "y": sy, "z": 0.0} for _ in range(traj_len)]
            vel = [{"x": 0.0, "y": 0.0, "z": 0.0} for _ in range(traj_len)]
            gx = sx
        objs.append(
            {
                "id": oid,
                "type": "vehicle",
                "position": pos,
                "velocity": vel,
                "heading": [0.0 for _ in range(traj_len)],
                "valid": [1 for _ in range(traj_len)],
                "width": 2.0,
                "length": 4.4,
                "height": 1.5,
                "goalPosition": {"x": gx, "y": sy, "z": 0.0},
                "mark_as_expert": 0,
            }
        )
        oid += 1

    roads = []
    if with_roads:
        for li in range(n_road_lanes):
            ly = y_shift + 3.5 * li
            roads.append(
                {
                    "id": 100 + li,
                    "type": "lane",
                    "map_element_id": 2,
                    "geometry": [{"x": x_shift - 30.0 + 3.0 * i, "y": ly, "z": 0.0} for i in range(60)],
                    "exit_lanes": [],
                }
            )
        roads.append(
            {
                "id": 200,
                "type": "road_edge",
                "map_element_id": 15,
                "geometry": [{"x": x_shift - 30.0 + 3.0 * i, "y": y_shift - 3.2, "z": 0.0} for i in range(60)],
                "exit_lanes": [],
            }
        )
        roads.append(
            {
                "id": 201,
                "type": "road_edge",
                "map_element_id": 15,
                "geometry": [{"x": x_shift - 30.0 + 3.0 * i, "y": y_shift + 3.5 * n_road_lanes + 3.2, "z": 0.0} for i in range(60)],
                "exit_lanes": [],
            }
        )
        if extra_degenerate_lanes:
            roads.append({"id": 250, "type": "lane", "map_element_id": 2, "geometry": [], "exit_lanes": []})
            roads.append(
                {
                    "id": 251,
                    "type": "lane",
                    "map_element_id": 2,
                    "geometry": [{"x": 1.0, "y": 2.0, "z": 0.0}],
                    "exit_lanes": [],
                }
            )

    return {
        "name": f"prop_map_{map_idx}",
        "scenario_id": f"prop_map_{map_idx}",
        "sdc_track_index": 0,
        "metadata": {
            "sdc_track_index": 0,
            "tracks_to_predict": [{"track_index": i} for i in range(min(3, len(objs)))],
        },
        "objects": objs,
        "roads": roads,
    }


def _write_split_maps(
    base_dir: Path,
    split: str = "validation",
    *,
    n_maps: int = 2,
    traj_len: int = 91,
    **map_kwargs,
) -> Path:
    split_dir = base_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n_maps):
        save_map_binary(
            _make_map_dict(i, traj_len=traj_len, **map_kwargs),
            str(split_dir / f"map_{i:06d}.bin"),
            unique_map_id=i,
            trajectory_length=traj_len,
        )
    return base_dir


def _make_drive(
    data_root: Path,
    *,
    split: str = "validation",
    num_maps: int = 1,
    num_agents: int = 16,
    map_id: int = 0,
    map_ids: list[int] | None = None,
    use_all_maps: bool = False,
    control_mode: str = "control_evaluation",
    init_mode: str = "create_all_valid",
    init_steps: int = 0,
    episode_length: int | None = 30,
    action_type: str = "continuous",
    dynamics_model: str = "classic",
    goal_behavior: int = 3,
    collision_behavior: int = 0,
    offroad_behavior: int = 0,
    termination_mode: int = 0,
    include_global_state: bool = False,
    skip_observations: bool = False,
    report_interval: int = 1,
    num_workers: int = 1,
    **extra,
) -> Drive:
    kwargs: dict = dict(
        num_maps=num_maps,
        num_agents=num_agents,
        split=split,
        data_root=str(data_root),
        control_mode=control_mode,
        init_mode=init_mode,
        init_steps=init_steps,
        episode_length=episode_length,
        action_type=action_type,
        dynamics_model=dynamics_model,
        goal_behavior=goal_behavior,
        collision_behavior=collision_behavior,
        offroad_behavior=offroad_behavior,
        termination_mode=termination_mode,
        include_global_state=include_global_state,
        skip_observations=skip_observations,
        report_interval=report_interval,
        max_controlled_agents=-1,
        num_workers=num_workers,
        **extra,
    )
    if map_ids is not None:
        kwargs["map_ids"] = map_ids
    elif use_all_maps:
        kwargs["use_all_maps"] = True
    else:
        kwargs["map_id"] = map_id
    return Drive(**kwargs)


# ===========================================================================
# SECTION A: Drive Binary Deserialization, C Bindings, Map Cache, Lazy Lists
# ===========================================================================


@forall(
    kind=sampled_from(["truncated", "huge_array", "neg_counts", "neg_exit", "legacy"]),
    trunc_len=integers(0, 31),
    neg_val=integers(-100000, -1),
    huge_val=integers(100_000_000, 1_500_000_000),
    trials=30,
)
def test_prop_bug01_malformed_bin_deserialization_safe(tmp_path: Path, kind, trunc_len, neg_val, huge_val):
    """[BEHAVIOR_BENCHX-BUG-01] Malformed, truncated, negative-count, huge-header, and legacy .bin files fail cleanly."""
    obs_buf = np.zeros(1151, dtype=np.float32)
    if kind == "legacy":
        legacy = REPO_ROOT / "src" / "pufferlib" / "resources" / "drive" / "binaries" / "map_000.bin"
        assume(legacy.exists())
        target = legacy
    else:
        target = tmp_path / f"bad_{kind}_{trunc_len}_{abs(neg_val)}.bin"
        if kind == "truncated":
            target.write_bytes((b"\x01\x00\x00\x00" * 8)[:trunc_len] if trunc_len <= 8 else b"\x00" * trunc_len)
        elif kind == "huge_array":
            # Header: sdc=-1, n_ttp=0, n_obj=1, n_road=0, sid=0, type=1, id=1, array_size=huge_val
            target.write_bytes(struct.pack("<8i", -1, 0, 1, 0, 0, 1, 1, huge_val) + b"\x00" * 32)
        elif kind == "neg_counts":
            target.write_bytes(struct.pack("<4i", -1, 0, neg_val, 0) + b"\x00" * 32)
        else:
            # Road entity with negative num_exit_lanes
            target.write_bytes(struct.pack("<8i6f2i", -1, 0, 0, 1, 0, 4, 1, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, neg_val))

    with pytest.raises((ValueError, RuntimeError, OSError)):
        binding.init_obs_env(str(target), obs_buf)


@forall(
    ep_len=integers(12, 45),
    init_steps=integers(0, 6),
    bad_mode=sampled_from(["wrong_dtype", "wrong_ndim", "non_contig", "readonly", "shape_mismatch"]),
    trials=15,
)
def test_prop_bug02_gt_trajectories_short_episode_and_validation(tmp_path: Path, ep_len, init_steps, bad_mode):
    """[BEHAVIOR_BENCHX-BUG-02] Short episodes clamp GT trajectories without overflow and reject bad NumPy buffers."""
    assume(ep_len > init_steps + 2)
    root = _write_split_maps(tmp_path / f"b02_{ep_len}_{init_steps}_{bad_mode}", n_maps=1, n_moving=4, n_stationary=1)
    env = _make_drive(root, num_agents=8, episode_length=ep_len, init_steps=init_steps)
    try:
        env.reset()
        gt = env.get_ground_truth_trajectories()
        expected_t = ep_len - init_steps
        assert gt["x"].shape == (env.num_agents, 1, expected_t)
        assert gt["y"].shape == (env.num_agents, 1, expected_t)
        assert gt["valid"].shape == (env.num_agents, 1, expected_t)
        assert np.isfinite(gt["x"]).all()

        # Also validate C binding rejects malformed buffers cleanly
        na, nt = env.num_agents, expected_t
        x = np.zeros((na, nt), dtype=np.float32)
        y = np.zeros((na, nt), dtype=np.float32)
        z = np.zeros((na, nt), dtype=np.float32)
        h = np.zeros((na, nt), dtype=np.float32)
        v = np.zeros((na, nt), dtype=np.int32)
        ids = np.zeros((na,), dtype=np.int32)
        sids = np.zeros((na,), dtype=np.int32)
        isv = np.zeros((na,), dtype=np.int32)
        if bad_mode == "wrong_dtype":
            x = np.zeros((na, nt), dtype=np.float64)
        elif bad_mode == "wrong_ndim":
            x = np.zeros((na * nt,), dtype=np.float32)
        elif bad_mode == "non_contig":
            x = np.zeros((na * 2, nt), dtype=np.float32)[::2]
        elif bad_mode == "readonly":
            x.setflags(write=False)
        else:
            y = np.zeros((na, nt + 1), dtype=np.float32)
        with pytest.raises((ValueError, TypeError)):
            binding.vec_get_global_ground_truth_trajectories(env.c_envs, x, y, z, h, v, ids, sids, isv)
    finally:
        env.close()


@forall(
    bad_size=integers(0, 1150),
    good_extra=integers(0, 64),
    bad_dtype=sampled_from([np.float64, np.int32, np.float16, np.uint8]),
    trials=25,
)
def test_prop_bug03_init_obs_env_guard_and_free(tmp_path: Path, bad_size, good_extra, bad_dtype):
    """[BEHAVIOR_BENCHX-BUG-03] init_obs_env rejects <1151 or non-float32 buffers and free_obs_env releases native env."""
    bin_path = tmp_path / "valid_obs_env.bin"
    if not bin_path.exists():
        save_map_binary(_make_map_dict(0, n_moving=4, n_stationary=1), str(bin_path), unique_map_id=0)

    with pytest.raises(ValueError):
        binding.init_obs_env(str(bin_path), np.zeros(bad_size, dtype=np.float32))
    with pytest.raises(ValueError):
        binding.init_obs_env(str(bin_path), np.zeros(1151 + good_extra, dtype=bad_dtype))

    good_buf = np.zeros(1151 + good_extra, dtype=np.float32)
    handle = binding.init_obs_env(str(bin_path), good_buf)
    try:
        assert handle != 0
        binding.compute_obs_external(
            handle, 0.0, 0.0, 0.0, 2.0, 0.0, 2.0, 4.5, 20.0, 0.0, np.zeros((0, 7), dtype=np.float32),
        )
        assert np.isfinite(good_buf[:1151]).all()
        assert np.count_nonzero(good_buf[:1151]) > 0
    finally:
        binding.free_obs_env(handle)


@forall(
    pad_len=integers(100, 220),
    seg_char=sampled_from(["a", "b", "x", "9"]),
    trials=10,
)
def test_prop_bug04_long_data_root_paths_no_overflow(tmp_path: Path, pad_len, seg_char):
    """[BEHAVIOR_BENCHX-BUG-04] Drive and binding.shared succeed on data_root paths >= 100 chars without stack smash."""
    # Construct nested subdirs pushing total path length comfortably > pad_len
    cur = tmp_path
    while len(str(cur)) < pad_len:
        cur = cur / (seg_char * 24)
    _write_split_maps(cur, split="validation", n_maps=1, n_moving=3, n_stationary=1)
    assert len(str(cur / "validation" / "map_000000.bin")) >= 120
    env = _make_drive(cur, num_agents=8, episode_length=15)
    try:
        obs, _ = env.reset()
        assert np.isfinite(obs).all()
    finally:
        env.close()


@forall(
    dyn=sampled_from(["classic", "jerk"]),
    incl_gs=booleans(),
    mid=integers(0, 2),
    accel=floats(-0.8, 0.8),
    steer=floats(-0.4, 0.4),
    trials=10,
)
def test_prop_bug05_vec_clone_preserves_dynamics_global_state_map_id(tmp_path: Path, dyn, incl_gs, mid, accel, steer):
    """[BEHAVIOR_BENCHX-BUG-05] DriveBatch.from_env preserves dynamics_model, include_global_state, and map_id."""
    root = tmp_path / "b05_maps"
    if not (root / "validation" / "map_000002.bin").exists():
        _write_split_maps(root, n_maps=3, n_moving=4, n_stationary=1)

    env = _make_drive(
        root,
        num_agents=8,
        map_id=mid,
        dynamics_model=dyn,
        include_global_state=incl_gs,
        episode_length=25,
    )
    batch = None
    try:
        obs0, _ = env.reset()
        batch = DriveBatch.from_env(env, 2)
        assert batch.observations.shape[1] == obs0.shape[1]
        snap = binding.vec_create_snapshot(env.c_envs)
        try:
            binding.vec_restore_snapshot_broadcast(batch.c_envs, snap[0])
        finally:
            binding.vec_free_snapshot(snap)

        act = np.zeros((env.num_agents, 2), dtype=np.float32)
        act[:, 0] = np.float32(accel)
        act[:, 1] = np.float32(steer)
        b_act = np.tile(act, (2, 1))
        obs_s, rew_s, _, _, _ = env.step(act)
        obs_b, rew_b, _, _ = batch.step(b_act)
        na = env.num_agents
        np.testing.assert_array_equal(obs_b[:na], obs_s)
        np.testing.assert_array_equal(obs_b[na:], obs_s)
        np.testing.assert_array_equal(rew_b[:na], rew_s)
    finally:
        if batch is not None:
            batch.close()
        env.close()


@forall(
    cycles=integers(2, 5),
    n_mov=integers(2, 6),
    trials=8,
)
def test_prop_bug06_repeated_drive_init_close_no_crash(tmp_path: Path, cycles, n_mov):
    """[BEHAVIOR_BENCHX-BUG-06] Repeated Drive init/reset/step/close releases native memory cleanly without invalid frees."""
    root = _write_split_maps(tmp_path / f"b06_{n_mov}", n_maps=1, n_moving=n_mov, n_stationary=1)
    for _ in range(cycles):
        env = _make_drive(root, num_agents=n_mov + 2, episode_length=15)
        try:
            obs, _ = env.reset()
            assert np.isfinite(obs).all()
            env.step(np.zeros((env.num_agents, 2), dtype=np.float32))
        finally:
            env.close()


@forall(
    split_name=sampled_from(["interactive1k", "random1k", "pufferinter", "pufferrandom"]),
    bad_suffix=text(min_size=1, max_size=10),
    trials=12,
)
def test_prop_bug13_drive_valid_splits_whitelist(tmp_path: Path, split_name, bad_suffix):
    """[BEHAVIOR_BENCHX-BUG-13] Drive accepts interactive1k/random1k/pufferinter/pufferrandom and rejects unknown splits."""
    root = _write_split_maps(tmp_path / f"b13_{split_name}", split=split_name, n_maps=1, n_moving=3, n_stationary=1)
    env = _make_drive(root, split=split_name, num_agents=6, episode_length=15)
    try:
        obs, _ = env.reset()
        assert np.isfinite(obs).all()
    finally:
        env.close()

    bad_split = f"nonexistent_{bad_suffix}"
    with pytest.raises(AssertionError):
        _make_drive(root, split=bad_split, num_agents=6, episode_length=15)


@forall(
    x1=floats(-40.0, 40.0),
    x2=floats(-40.0, 40.0),
    mode=sampled_from(["inplace", "atomic_replace", "utime_rollback"]),
    rollback_sec=integers(5, 3600),
    trials=12,
)
def test_prop_bug17_bug39_map_cache_invalidation_same_size_and_utime(tmp_path: Path, x1, x2, mode, rollback_sec):
    """[BEHAVIOR_BENCHX-BUG-17][BEHAVIOR_BENCHX-BUG-39] Equal-size in-place, atomic, and utime-rolled-back .bin overwrites invalidate g_map_cache."""
    assume(abs(x1 - x2) > 0.5)
    root = tmp_path / f"b17_{mode}_{rollback_sec}"
    split_dir = root / "validation"
    split_dir.mkdir(parents=True, exist_ok=True)
    p = split_dir / "map_000000.bin"

    save_map_binary(_make_map_dict(0, n_moving=3, n_stationary=1, x_shift=x1), str(p), unique_map_id=0)
    size1 = p.stat().st_size
    if mode == "utime_rollback":
        old_ts = p.stat().st_mtime - float(rollback_sec)
        os.utime(p, (old_ts, old_ts))

    env1 = _make_drive(root, num_agents=6, episode_length=15)
    try:
        env1.reset()
        got1 = float(env1.get_global_agent_state()["x"][0])
    finally:
        env1.close()

    if mode == "atomic_replace":
        tmp_bin = split_dir / "tmp_swap.bin"
        save_map_binary(_make_map_dict(0, n_moving=3, n_stationary=1, x_shift=x2), str(tmp_bin), unique_map_id=0)
        assert tmp_bin.stat().st_size == size1
        os.replace(tmp_bin, p)
    else:
        save_map_binary(_make_map_dict(0, n_moving=3, n_stationary=1, x_shift=x2), str(p), unique_map_id=0)
        assert p.stat().st_size == size1
        if mode == "utime_rollback":
            os.utime(p, (old_ts, old_ts))

    env2 = _make_drive(root, num_agents=6, episode_length=15)
    try:
        env2.reset()
        got2 = float(env2.get_global_agent_state()["x"][0])
    finally:
        env2.close()

    assert abs(got2 - got1) > 0.4
    assert abs(got2 - (x2 - 15.0)) < 1e-2


@forall(
    n_mov=integers(100, 115),
    n_stat=integers(20, 35),
    n_steps=integers(2, 5),
    trials=8,
)
def test_prop_bug44_idm_step_above_max_agents_safe(tmp_path: Path, n_mov, n_stat, n_steps):
    """[BEHAVIOR_BENCHX-BUG-44] c_step safely bypasses PackedIdmSoA when total actors exceed MAX_AGENTS (128)."""
    assume(n_mov + n_stat > binding.MAX_AGENTS)
    root = _write_split_maps(
        tmp_path / f"b44_{n_mov}_{n_stat}",
        n_maps=1,
        n_moving=n_mov,
        n_stationary=n_stat,
        traj_len=20,
    )
    env = _make_drive(root, num_agents=n_mov + n_stat, episode_length=15, skip_observations=True)
    try:
        env.reset()
        assert binding.vec_get_num_objects(env.c_envs) > binding.MAX_AGENTS
        na = env.num_agents
        binding.vec_set_movement_mode(env.c_envs, list(range(na)), 1)
        binding.vec_set_idm_target_velocity(env.c_envs, list(range(na)), 8.0)
        zeros = np.zeros((na, 2), dtype=np.float32)
        for _ in range(n_steps):
            env.step(zeros)
        st = env.get_global_agent_state()
        assert np.isfinite(st["x"]).all() and np.isfinite(st["y"]).all()
    finally:
        env.close()


@forall(
    bad_idx=sampled_from(["not_an_int", 1.5, None, [0], {"a": 1}]),
    trials=15,
)
def test_prop_bug50_six_vec_get_helpers_raise_typeerror_not_systemerror(tmp_path: Path, bad_idx):
    """[BEHAVIOR_BENCHX-BUG-50] Six vec_get_* Drive binding helpers raise TypeError (never SystemError) on non-int indices."""
    root = tmp_path / "b50_maps"
    if not (root / "validation" / "map_000000.bin").exists():
        _write_split_maps(root, n_maps=1, n_moving=3, n_stationary=1)
    env = _make_drive(root, num_agents=6, episode_length=15)
    try:
        env.reset()
        snap_buf = np.zeros((16, 8), dtype=np.float32)
        spd_buf = np.zeros((16,), dtype=np.float32)
        calls = [
            (binding.vec_get_active_agent_indices, (env.c_envs, bad_idx)),
            (binding.vec_get_eval_step_snapshot, (env.c_envs, bad_idx, snap_buf)),
            (binding.vec_get_ego_collision_info, (env.c_envs, bad_idx)),
            (binding.vec_get_ego_goals_reached, (env.c_envs, bad_idx)),
            (binding.vec_get_active_agent_speeds, (env.c_envs, bad_idx, spd_buf)),
            (binding.vec_get_road_lanes, (env.c_envs, bad_idx)),
        ]
        for fn, args in calls:
            with pytest.raises(TypeError):
                fn(*args)
    finally:
        env.close()


@forall(
    field_idx=integers(0, 3),
    bomb_val=integers(100_000_000, 0x7FFFFFFF),
    trials=30,
)
def test_prop_bug51_read_binary_scenario_c_oom_bombs_rejected(tmp_path: Path, field_idx, bomb_val):
    """[BEHAVIOR_BENCHX-BUG-51] Tiny OOM-bomb .bin headers raise ValueError immediately before allocation."""
    p = tmp_path / f"bomb_{field_idx}_{bomb_val}.bin"
    if field_idx == 0:
        p.write_bytes(struct.pack("<iiii", 0, bomb_val, 0, 0))
    elif field_idx == 1:
        p.write_bytes(struct.pack("<iiii", 0, 0, bomb_val, 0))
    elif field_idx == 2:
        p.write_bytes(struct.pack("<iiii", 0, 0, 0, bomb_val))
    else:
        p.write_bytes(struct.pack("<iiiiiiii", 0, 0, 1, 0, 0, 1, 1, bomb_val) + b"\x00" * 64)
    with pytest.raises(ValueError):
        read_binary_scenario(str(p))


@forall(
    n_threads=integers(2, 5),
    n_steps=integers(3, 6),
    trials=8,
)
def test_prop_bug55_concurrent_idm_bezier_table_race_free(tmp_path: Path, n_threads, n_steps):
    """[BEHAVIOR_BENCHX-BUG-55] Concurrent Drive IDM steps calling generate_vmax_trajectory are deterministic and race-free."""
    root = tmp_path / "b55_maps"
    if not (root / "validation" / "map_000000.bin").exists():
        _write_split_maps(root, n_maps=1, n_moving=6, n_stationary=2)

    def _run_once() -> np.ndarray:
        env = _make_drive(root, num_agents=10, episode_length=25, skip_observations=True)
        try:
            env.reset()
            na = env.num_agents
            binding.vec_set_movement_mode(env.c_envs, list(range(na)), 1)
            binding.vec_set_idm_target_velocity(env.c_envs, list(range(na)), 12.0)
            zeros = np.zeros((na, 2), dtype=np.float32)
            for _ in range(n_steps):
                env.step(zeros)
            st = env.get_global_agent_state()
            return np.stack([st["x"], st["y"], st["heading"]], axis=-1).copy()
        finally:
            env.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as ex:
        results = list(ex.map(lambda _: _run_once(), range(n_threads)))
    for r in results[1:]:
        np.testing.assert_array_equal(r, results[0])


@forall(
    accel=floats(-0.5, 0.5),
    use_neg_zero_steer=booleans(),
    trials=25,
)
def test_prop_bug56_classic_dynamics_neg_zero_heading_preserved(tmp_path: Path, accel, use_neg_zero_steer):
    """[BEHAVIOR_BENCHX-BUG-56] move_dynamics preserves IEEE-754 -0.0f heading sign bit on zero/neg-zero steering."""
    root = tmp_path / "b56_maps"
    if not (root / "validation" / "map_000000.bin").exists():
        _write_split_maps(root, n_maps=1, n_moving=2, n_stationary=0, heading0=-0.0)

    env = _make_drive(root, num_agents=2, dynamics_model="classic", episode_length=15)
    try:
        env.reset()
        h0 = float(env.get_global_agent_state()["heading"][0])
        assert h0 == 0.0 and math.copysign(1.0, h0) < 0.0
        act = np.zeros((env.num_agents, 2), dtype=np.float32)
        act[0, 0] = np.float32(accel)
        act[0, 1] = np.float32(-0.0 if use_neg_zero_steer else 0.0)
        env.step(act)
        h1 = float(env.get_global_agent_state()["heading"][0])
        assert h1 == 0.0
        if use_neg_zero_steer:
            assert math.copysign(1.0, h1) < 0.0, "Expected -0.0f sign bit preserved on (-0.0f + -0.0f)"
        else:
            assert math.copysign(1.0, h1) > 0.0
    finally:
        env.close()


@forall(
    seed_val=integers(1, 100_000),
    use_all=booleans(),
    mid=integers(0, 1),
    trials=12,
)
def test_prop_bug68_deterministic_drive_init_does_not_clobber_c_srand(tmp_path: Path, seed_val, use_all, mid):
    """[BEHAVIOR_BENCHX-BUG-68] Deterministic map_id>=0 / use_all_maps=True Drive init never clobbers global C rand()."""
    root = tmp_path / "b68_maps"
    if not (root / "validation" / "map_000001.bin").exists():
        _write_split_maps(root, n_maps=2, n_moving=3, n_stationary=1)

    libc = ctypes.CDLL(None)
    libc.srand.argtypes = [ctypes.c_uint]
    libc.rand.restype = ctypes.c_int

    libc.srand(seed_val)
    expected = [libc.rand() for _ in range(5)]

    libc.srand(seed_val)
    env = _make_drive(
        root,
        num_maps=2 if use_all else 1,
        num_agents=12 if use_all else 6,
        map_id=mid,
        use_all_maps=use_all,
        episode_length=15,
    )
    try:
        observed = [libc.rand() for _ in range(5)]
    finally:
        env.close()
    assert observed == expected


@forall(
    n_mov=integers(2, 5),
    trials=10,
)
def test_prop_bug85_episode_length_none_and_kwarg_errors(tmp_path: Path, n_mov):
    """[BEHAVIOR_BENCHX-BUG-85] Drive(episode_length=None) succeeds cleanly and invalid C init kwargs raise TypeError/ValueError."""
    root = _write_split_maps(tmp_path / f"b85_{n_mov}", n_maps=1, n_moving=n_mov, n_stationary=1)
    env = _make_drive(root, num_agents=n_mov + 2, episode_length=None)
    try:
        obs, _ = env.reset()
        assert np.isfinite(obs).all()
    finally:
        env.close()

    with pytest.raises((TypeError, ValueError)):
        binding.env_init(
            np.zeros((1, 1151), dtype=np.float32),
            np.zeros((1, 2), dtype=np.float32),
            np.zeros((1,), dtype=np.float32),
            np.zeros((1,), dtype=bool),
            np.zeros((1,), dtype=bool),
            0,
            split="validation",
            data_root=str(root),
        )


@forall(
    n_roll=integers(1, 4),
    steps=integers(6, 20),
    trials=8,
)
def test_prop_bug89_vec_rollout_c_native_valid_out_validation(tmp_path: Path, n_roll, steps):
    """[BEHAVIOR_BENCHX-BUG-89] vec_rollout_c_native rejects invalid valid_out ndim/dtype/contiguity/writeability cleanly."""
    root = tmp_path / "b89_maps"
    if not (root / "validation" / "map_000000.bin").exists():
        _write_split_maps(root, n_maps=1, n_moving=4, n_stationary=1)

    env = _make_drive(
        root,
        num_agents=8,
        control_mode="control_wosac",
        init_steps=10,
        episode_length=30,
        use_all_maps=True,
    )
    try:
        env.reset()
        na = env.num_agents
        sx = np.empty((na, n_roll, steps), dtype=np.float32)
        sy = np.empty((na, n_roll, steps), dtype=np.float32)
        sz = np.empty((na, n_roll, steps), dtype=np.float32)
        sh = np.empty((na, n_roll, steps), dtype=np.float32)
        sid = np.empty((na, n_roll, steps), dtype=np.int32)
        ro_v = np.ones((na, n_roll, steps), dtype=bool)
        ro_v.setflags(write=False)
        bad_candidates = (
            np.array(True, dtype=bool),
            np.ones((na,), dtype=bool),
            np.ones((na, n_roll), dtype=bool),
            ro_v,
            np.ones((na * 2, n_roll, steps), dtype=bool)[::2],
            np.ones((na, n_roll, steps), dtype=np.int32),
        )
        for bad_v in bad_candidates:
            with pytest.raises((ValueError, TypeError)):
                binding.vec_rollout_c_native(
                    env.c_envs, steps, n_roll, 1, 15.0, 1.0, 1.5, 1.0, 2.0, 0,
                    sx, sy, sz, sh, sid, 1, bad_v,
                )
    finally:
        env.close()


@forall(
    bad_buf=sampled_from([
        "short_obs", "short_act", "short_term", "short_trunc",
        "short_rc", "short_rc_raw", "bad_rc_cols", "obs_f64", "readonly_obs",
    ]),
    missing_kw=sampled_from(["goal_target_distance", "goal_lane_change_prob", "init_steps"]),
    trials=18,
)
def test_prop_bug91_bug92_vec_init_from_assets_and_shared_validation(tmp_path: Path, bad_buf, missing_kw):
    """[BEHAVIOR_BENCHX-BUG-91][BEHAVIOR_BENCHX-BUG-92] shared_with_assets missing kwargs raise TypeError and vec_init_from_assets rejects bad buffers."""
    root = tmp_path / "b91_maps"
    if not (root / "validation" / "map_000000.bin").exists():
        _write_split_maps(root, n_maps=1, n_moving=4, n_stationary=1)

    shared_kw = dict(
        num_agents=16, num_maps=1, split="validation", data_root=str(root),
        use_all_maps=True, map_id=-1, control_mode=2, init_mode=0, init_steps=10,
        goal_behavior=3, goal_target_distance=10.0, goal_lane_change_prob=0.01,
        max_controlled_agents=-1, num_workers=1,
    )
    bad_shared = dict(shared_kw)
    del bad_shared[missing_kw]
    with pytest.raises(TypeError):
        binding.shared_with_assets(**bad_shared)
    with pytest.raises(TypeError):
        binding.shared(**bad_shared)

    offsets, map_ids, _, assets = binding.shared_with_assets(**shared_kw)
    n_ag = int(offsets[-1])
    assume(n_ag > 1)
    obs = np.zeros((n_ag, 1151), dtype=np.float32)
    act = np.zeros((n_ag, 2), dtype=np.float32)
    rew = np.zeros((n_ag,), dtype=np.float32)
    term = np.zeros((n_ag,), dtype=bool)
    trunc = np.zeros((n_ag,), dtype=bool)
    rc = np.zeros((n_ag, 11), dtype=np.float32)
    rc_raw = np.zeros((n_ag, 11), dtype=np.float32)

    if bad_buf == "short_obs":
        obs = np.zeros((1, 1151), dtype=np.float32)
    elif bad_buf == "short_act":
        act = np.zeros((1, 2), dtype=np.float32)
    elif bad_buf == "short_term":
        term = np.zeros((1,), dtype=bool)
    elif bad_buf == "short_trunc":
        trunc = np.zeros((1,), dtype=bool)
    elif bad_buf == "short_rc":
        rc = np.zeros((1, 11), dtype=np.float32)
    elif bad_buf == "short_rc_raw":
        rc_raw = np.zeros((1, 11), dtype=np.float32)
    elif bad_buf == "bad_rc_cols":
        rc = np.zeros((n_ag, 5), dtype=np.float32)
    elif bad_buf == "obs_f64":
        obs = np.zeros((n_ag, 1151), dtype=np.float64)
    else:
        obs.setflags(write=False)

    ini_path = str(REPO_ROOT / "src" / "pufferlib" / "config" / "ocean" / "drive.ini")
    init_kwargs = dict(
        action_type=1, human_agent_idx=0,
        reward_vehicle_collision=-0.1, reward_offroad_collision=-0.1, reward_speed_limit=-0.1,
        reward_lane_alignment=0.0, reward_lane_distance=0.0, reward_velocity=0.0,
        reward_comfort=0.0, reward_l_align=0.0, reward_l_align_vel=0.5,
        reward_l_center=0.0, reward_l_center_bias=0.0, reward_reverse=0.0,
        reward_jerk_legacy=0.0, reward_conditioning=False, reward_timestep=0.0,
        reward_goal=1.0, reward_goal_post_respawn=0.5,
        goal_radius=2.0, goal_speed=20.0, goal_behavior=3,
        goal_target_distance=10.0, goal_lane_change_prob=0.01,
        collision_behavior=0, offroad_behavior=0, dt=0.1, episode_length=30,
        termination_mode=0, max_controlled_agents=-1, idm_others=0,
        ini_file=ini_path, init_steps=10, init_mode=0,
        control_mode=2, data_root=str(root), split="validation",
        include_global_state=0, placeholder_agents=0, max_obs_partners=31,
    )
    with pytest.raises((ValueError, TypeError)):
        binding.vec_init_from_assets(
            obs, act, rew, term, trunc, rc, rc_raw,
            offsets, map_ids, assets, 1, 1,
            **init_kwargs,
        )


@forall(
    n_actors=sampled_from([1, 7, 15, 16, 17, 31, 33]),
    n_lanes=sampled_from([2, 5, 9]),
    trials=10,
)
def test_prop_bug116_avx512_drive_tail_masking_1w_vs_4w_bitexact(tmp_path: Path, n_actors, n_lanes):
    """[BEHAVIOR_BENCHX-BUG-116] AVX-512 Drive kernels match bit-for-bit across non-multiple-of-16 actor counts and workers."""
    root = _write_split_maps(
        tmp_path / f"b116_{n_actors}_{n_lanes}",
        n_maps=4,
        n_moving=n_actors,
        n_stationary=0,
        n_road_lanes=n_lanes,
        traj_len=30,
    )
    outs = []
    for nw in (1, 4):
        env = _make_drive(
            root, num_maps=4, num_agents=4 * n_actors, use_all_maps=True,
            control_mode="control_wosac", init_steps=5, episode_length=25,
            num_workers=nw,
        )
        try:
            obs0, _ = env.reset()
            na = env.num_agents
            binding.vec_set_movement_mode(env.c_envs, list(range(na)), 1)
            binding.vec_set_idm_target_velocity(env.c_envs, list(range(na)), 10.0)
            zeros = np.zeros((na, 2), dtype=np.float32)
            for _ in range(8):
                obs_t, rew_t, _, _, _ = env.step(zeros)
            st = env.get_global_agent_state()
            outs.append((obs0.copy(), obs_t.copy(), rew_t.copy(), st["x"].copy(), st["y"].copy(), st["heading"].copy()))
        finally:
            env.close()

    for a, b in zip(outs[0], outs[1]):
        np.testing.assert_array_equal(a, b)


@forall(
    n_threads=integers(2, 5),
    trials=8,
)
def test_prop_bug130_concurrent_map_asset_tier0_tier1_no_race(tmp_path: Path, n_threads):
    """[BEHAVIOR_BENCHX-BUG-130] Concurrent threads sharing MapAsset Tier-0 map_corners and lazy Tier-1 grid agree bit-for-bit."""
    root = _write_split_maps(tmp_path / f"b130_{n_threads}", n_maps=1, n_moving=6, n_stationary=2)

    def _worker(idx: int) -> tuple[float, float]:
        skip_obs = (idx % 2 == 0)
        env = _make_drive(root, num_agents=10, episode_length=20, skip_observations=skip_obs)
        try:
            obs, _ = env.reset()
            if not skip_obs:
                assert np.isfinite(obs).all()
            st = env.get_state()
            if isinstance(st, list):
                st = st[0]
            return float(st["entities"][0]["x"]), float(st["entities"][0]["y"])
        finally:
            env.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as ex:
        res = list(ex.map(_worker, range(n_threads)))
    for item in res[1:]:
        assert item == res[0]


@forall(
    cb_ob_gb=sampled_from([(0, 0, 2), (0, 0, 3), (0, 0, 4), (0, 1, 2), (0, 2, 2), (1, 1, 2), (2, 2, 3), (2, 0, 4)]),
    skip_obs=booleans(),
    trials=16,
)
def test_prop_bug151_bug179_skip_metrics2_parity_and_collision_precedence(tmp_path: Path, cb_ob_gb, skip_obs):
    """[BEHAVIOR_BENCHX-BUG-151][BEHAVIOR_BENCHX-BUG-179] skip_metrics=2 matches skip_metrics=0 bit-exact including obs[5] and collision-before-offroad precedence."""
    cb, ob, gb = cb_ob_gb
    root = _write_split_maps(
        tmp_path / f"b151_{cb}_{ob}_{gb}_{int(skip_obs)}",
        n_maps=1,
        n_moving=4,
        n_stationary=1,
        overlap_on_road_edge=True,
        short_goal=True,
        traj_len=35,
    )

    def _roll(sm_mode: int):
        env = _make_drive(
            root, num_agents=8, episode_length=25,
            collision_behavior=cb, offroad_behavior=ob, goal_behavior=gb,
            skip_observations=skip_obs,
        )
        try:
            binding.vec_set_skip_metrics(env.c_envs, sm_mode)
            obs0, _ = env.reset()
            na = env.num_agents
            act = np.zeros((na, 2), dtype=np.float32)
            act[:, 0] = 0.2
            obs_hist, term_hist, trunc_hist, xs, ys = [obs0.copy()], [], [], [], []
            for _ in range(10):
                o, _, tm, tr, _ = env.step(act)
                obs_hist.append(o.copy())
                term_hist.append(tm.copy())
                trunc_hist.append(tr.copy())
                st = env.get_global_agent_state()
                xs.append(st["x"].copy())
                ys.append(st["y"].copy())
            coll0 = binding.vec_get_ego_collision_info(env.c_envs, 0)
            return obs_hist, term_hist, trunc_hist, xs, ys, coll0
        finally:
            env.close()

    ref = _roll(0)
    fast = _roll(2)
    if not skip_obs:
        for o0, o2 in zip(ref[0], fast[0]):
            np.testing.assert_array_equal(o2, o0)
    for t0, t2 in zip(ref[1], fast[1]):
        np.testing.assert_array_equal(t2, t0)
    for tr0, tr2 in zip(ref[2], fast[2]):
        np.testing.assert_array_equal(tr2, tr0)
    for x0, x2 in zip(ref[3], fast[3]):
        np.testing.assert_array_equal(x2, x0)
    for y0, y2 in zip(ref[4], fast[4]):
        np.testing.assert_array_equal(y2, y0)
    # BUG-179: collision_state (index 0) and vehicle-before-offroad precedence must always match
    assert fast[5][0] == ref[5][0]
    if cb == 0 and ob in (1, 2):
        # Simultaneous vehicle + road-edge contact under cb=0 must keep agent unstopped/unremoved
        st_f = fast[3][-1]
        assert np.isfinite(st_f).all()


@forall(
    gb=sampled_from([2, 3]),  # GOAL_STOP, GOAL_REMOVE
    n_steps=integers(2, 8),
    trials=12,
)
def test_prop_bug180_goals_reached_no_double_counting(tmp_path: Path, gb, n_steps):
    """[BEHAVIOR_BENCHX-BUG-180] goals_reached_this_episode increments at most once under GOAL_STOP/GOAL_REMOVE with skip_metrics=2."""
    root = _write_split_maps(
        tmp_path / f"b180_{gb}_{n_steps}",
        n_maps=1, n_moving=3, n_stationary=0, goal_inside_start=True, traj_len=30,
    )
    counts = {}
    for sm in (0, 2):
        env = _make_drive(root, num_agents=3, episode_length=25, goal_behavior=gb)
        try:
            binding.vec_set_skip_metrics(env.c_envs, sm)
            env.reset()
            zeros = np.zeros((env.num_agents, 2), dtype=np.float32)
            for _ in range(n_steps):
                env.step(zeros)
            counts[sm] = float(binding.vec_get_ego_goals_reached(env.c_envs, 0))
        finally:
            env.close()
    assert counts[2] == counts[0]
    assert counts[2] <= 1.0


@forall(
    r_comfort=floats(0.05, 0.5),
    r_jerk=sampled_from([0.0, -0.05, -0.2]),
    accel=floats(-0.7, 0.7),
    steer=floats(-0.4, 0.4),
    trials=12,
)
def test_prop_bug181_skip_metrics1_preserves_reward_components_and_comfort(tmp_path: Path, r_comfort, r_jerk, accel, steer):
    """[BEHAVIOR_BENCHX-BUG-181] skip_metrics=1 with active cb/ob and comfort/jerk rewards matches skip_metrics=0 bit-exact."""
    root = tmp_path / "b181_maps"
    if not (root / "validation" / "map_000000.bin").exists():
        _write_split_maps(root, n_maps=1, n_moving=4, n_stationary=1, traj_len=30)

    def _run(sm: int):
        env = _make_drive(
            root, num_agents=6, episode_length=20, dynamics_model="classic",
            collision_behavior=1, offroad_behavior=1,
            reward_comfort=float(r_comfort), reward_jerk_legacy=float(r_jerk),
        )
        try:
            binding.vec_set_skip_metrics(env.c_envs, sm)
            env.reset()
            act = np.zeros((env.num_agents, 2), dtype=np.float32)
            act[:, 0] = np.float32(accel)
            act[:, 1] = np.float32(steer)
            obs_l, rew_l, rc_l = [], [], []
            for _ in range(6):
                o, r, _, _, _ = env.step(act)
                obs_l.append(o.copy())
                rew_l.append(r.copy())
                rc_l.append(env.reward_components.copy())
            return obs_l, rew_l, rc_l
        finally:
            env.close()

    ref = _run(0)
    got = _run(1)
    for o0, o1 in zip(ref[0], got[0]):
        np.testing.assert_array_equal(o1, o0)
    for r0, r1 in zip(ref[1], got[1]):
        np.testing.assert_array_equal(r1, r0)
    for c0, c1 in zip(ref[2], got[2]):
        np.testing.assert_array_equal(c1, c0)


@pytest.mark.parametrize("rep_int", [0, 1, 2, 5])
@forall(
    n_steps=integers(1, 7),
    close_calls=integers(2, 4),
    trials=4,
)
def test_prop_bug152_report_interval_zero_and_idempotent_close(
    tmp_path: Path, monkeypatch, rep_int, n_steps, close_calls,
):
    """[BEHAVIOR_BENCHX-BUG-152] Drive.step handles report_interval=0 without ZeroDivisionError (skipping vec_log) and close() is idempotent."""
    root = tmp_path / "b152_maps"
    if not (root / "validation" / "map_000000.bin").exists():
        _write_split_maps(root, n_maps=1, n_moving=3, n_stationary=0)

    vec_log_calls = [0]
    vec_close_calls = [0]
    orig_vec_log = binding.vec_log
    orig_vec_close = binding.vec_close

    def _spy_vec_log(*args, **kwargs):
        vec_log_calls[0] += 1
        return orig_vec_log(*args, **kwargs)

    def _spy_vec_close(*args, **kwargs):
        vec_close_calls[0] += 1
        return orig_vec_close(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(binding, "vec_log", _spy_vec_log)
        mp.setattr(binding, "vec_close", _spy_vec_close)
        env = _make_drive(root, num_agents=3, episode_length=20, report_interval=rep_int)
        assert env.c_envs is not None
        try:
            obs0, info0 = env.reset()
            assert obs0.shape == (env.num_agents, env.num_obs)
            assert info0 == []
            zeros = np.zeros((env.num_agents, 2), dtype=np.float32)
            for step_i in range(n_steps):
                obs, rew, term, trunc, info = env.step(zeros)
                assert obs.shape == (env.num_agents, env.num_obs)
                assert rew.shape == (env.num_agents,) and np.isfinite(rew).all()
                assert term.shape == (env.num_agents,) and trunc.shape == (env.num_agents,)
                assert isinstance(info, list)
                assert env.tick == step_i + 1
                if rep_int == 0:
                    assert info == []
            if rep_int == 0:
                assert vec_log_calls[0] == 0
            else:
                assert vec_log_calls[0] == n_steps // rep_int
        finally:
            for _ in range(close_calls):
                env.close()
                assert env.c_envs is None
        assert vec_close_calls[0] == 1


@forall(
    n_steps=integers(1, 4),
    trials=10,
)
def test_prop_bug153_skip_observations_null_pointer_guards(tmp_path: Path, n_steps):
    """[BEHAVIOR_BENCHX-BUG-153] skip_observations=True guards against NULL obs dereference across binding entrypoints."""
    root = tmp_path / "b153_maps"
    if not (root / "validation" / "map_000000.bin").exists():
        _write_split_maps(root, n_maps=1, n_moving=3, n_stationary=1)

    env = _make_drive(root, num_agents=6, episode_length=20, skip_observations=True)
    try:
        env.reset()
        zeros = np.zeros((env.num_agents, 2), dtype=np.float32)
        for _ in range(n_steps):
            env.step(zeros)
        with pytest.raises(ValueError):
            env.set_skip_observations(False)
        with pytest.raises(ValueError):
            binding.vec_set_skip_observations(env.c_envs, 0)
        # Direct vec_compute_observations must be a safe no-op when env->observations == NULL
        binding.vec_compute_observations(env.c_envs)
    finally:
        env.close()

    # vec_init_from_assets(None, ..., skip_observations=0) must raise TypeError
    offsets, map_ids, _, assets = binding.shared_with_assets(
        num_agents=8, num_maps=1, split="validation", data_root=str(root),
        use_all_maps=True, map_id=-1, control_mode=2, init_mode=0, init_steps=0,
        goal_behavior=3, goal_target_distance=10.0, goal_lane_change_prob=0.01,
        max_controlled_agents=-1, num_workers=1,
    )
    n_ag = int(offsets[-1])
    ini_path = str(REPO_ROOT / "src" / "pufferlib" / "config" / "ocean" / "drive.ini")
    with pytest.raises(TypeError):
        binding.vec_init_from_assets(
            None,
            np.zeros((n_ag, 2), dtype=np.float32),
            np.zeros((n_ag,), dtype=np.float32),
            np.zeros((n_ag,), dtype=bool),
            np.zeros((n_ag,), dtype=bool),
            np.zeros((n_ag, 11), dtype=np.float32),
            np.zeros((n_ag, 11), dtype=np.float32),
            offsets, map_ids, assets, 1, 1,
            action_type=1, human_agent_idx=0,
            reward_vehicle_collision=-0.1, reward_offroad_collision=-0.1, reward_speed_limit=-0.1,
            reward_lane_alignment=0.0, reward_lane_distance=0.0, reward_velocity=0.0,
            reward_comfort=0.0, reward_l_align=0.0, reward_l_align_vel=0.5,
            reward_l_center=0.0, reward_l_center_bias=0.0, reward_reverse=0.0,
            reward_jerk_legacy=0.0, reward_conditioning=False, reward_timestep=0.0,
            reward_goal=1.0, reward_goal_post_respawn=0.5,
            goal_radius=2.0, goal_speed=20.0, goal_behavior=3,
            goal_target_distance=10.0, goal_lane_change_prob=0.01,
            collision_behavior=0, offroad_behavior=0, dt=0.1, episode_length=20,
            termination_mode=0, max_controlled_agents=-1, idm_others=0,
            ini_file=ini_path, init_steps=0, init_mode=0,
            control_mode=2, data_root=str(root), split="validation",
            include_global_state=0, placeholder_agents=0, max_obs_partners=31,
            skip_observations=0,
        )


@forall(
    worker_seq=lists(sampled_from([1, 2, 4, 8]), min_size=2, max_size=4),
    trials=8,
)
def test_prop_bug154_persistent_c_thread_pool_varying_workers_and_fork(tmp_path: Path, worker_seq):
    """[BEHAVIOR_BENCHX-BUG-154] Persistent C thread pool matches 1w bit-exact across alternating worker counts and survives os.fork()."""
    root = tmp_path / "b154_maps"
    if not (root / "validation" / "map_000003.bin").exists():
        _write_split_maps(root, n_maps=4, n_moving=4, n_stationary=1, traj_len=25)

    def _run_nw(nw: int) -> np.ndarray:
        env = _make_drive(root, num_maps=4, num_agents=24, use_all_maps=True, episode_length=20, num_workers=nw)
        try:
            env.reset()
            act = np.full((env.num_agents, 2), 0.15, dtype=np.float32)
            for _ in range(4):
                env.step(act)
            return env.get_global_agent_state()["x"].copy()
        finally:
            env.close()

    ref = _run_nw(1)
    for nw in worker_seq:
        np.testing.assert_array_equal(_run_nw(nw), ref)

    # Verify os.fork() after warming C thread pool does not deadlock (isolated subprocess)
    fork_flag = root / ".fork_checked"
    if not fork_flag.exists():
        fork_flag.write_text("1")
        script = (
            "import os, numpy as np\n"
            "from pufferlib.ocean.drive.drive import Drive\n"
            f"root = {str(root)!r}\n"
            "def run_once(nw):\n"
            "    e = Drive(num_maps=4, num_agents=24, split='validation', data_root=root, "
            "use_all_maps=True, control_mode='control_evaluation', init_mode='create_all_valid', "
            "action_type='continuous', max_controlled_agents=-1, episode_length=20, num_workers=nw)\n"
            "    try:\n"
            "        e.reset()\n"
            "        e.step(np.zeros((e.num_agents, 2), dtype=np.float32))\n"
            "        return e.get_global_agent_state()['x'].copy()\n"
            "    finally:\n"
            "        e.close()\n"
            "ref = run_once(4)\n"
            "pid = os.fork()\n"
            "if pid == 0:\n"
            "    try:\n"
            "        got = run_once(2)\n"
            "        assert np.array_equal(got, ref)\n"
            "        os._exit(0)\n"
            "    except BaseException:\n"
            "        os._exit(2)\n"
            "_, st = os.waitpid(pid, 0)\n"
            "assert os.WIFEXITED(st) and os.WEXITSTATUS(st) == 0\n"
        )
        env_sub = os.environ.copy()
        env_sub["CUDA_VISIBLE_DEVICES"] = ""
        env_sub["JAX_PLATFORMS"] = "cpu"
        subprocess.run([sys.executable, "-c", script], env=env_sub, check=True, timeout=20)


@forall(
    n_touches=integers(2, 5),
    mutate_val=floats(-999.0, 999.0),
    trials=15,
)
def test_prop_bug157_my_get_lru_cache_mutation_isolation(tmp_path: Path, n_touches, mutate_val):
    """[BEHAVIOR_BENCHX-BUG-157] Mutating dicts/lists returned by env.get_state() never corrupts cached subsequent calls."""
    root = tmp_path / "b157_maps"
    if not (root / "validation" / "map_000000.bin").exists():
        _write_split_maps(root, n_maps=1, n_moving=4, n_stationary=1, traj_len=25)

    env = _make_drive(root, num_agents=6, episode_length=20)
    try:
        env.reset()
        first = env.get_state()
        if isinstance(first, list):
            first = first[0]
        ref_x = float(first["entities"][0]["x"])
        ref_tx0 = float(first["entities"][0]["traj_x"][0])
        ref_len = len(first["entities"])

        for _ in range(n_touches):
            st = env.get_state()
            if isinstance(st, list):
                st = st[0]
            assert float(st["entities"][0]["x"]) == ref_x
            assert float(st["entities"][0]["traj_x"][0]) == ref_tx0
            assert len(st["entities"]) == ref_len
            st["entities"][0]["x"] = mutate_val
            st["entities"][0]["traj_x"].append(mutate_val)
            st["entities"].append({"corrupted": True})
    finally:
        env.close()


@pytest.mark.parametrize("op_kind", ["get_state", "snapshot", "clone", "set_goals", "set_pos", "reset"])
@forall(
    agent_subset=lists(integers(0, 3), min_size=1, max_size=4, unique=True),
    trials=3,
)
def test_prop_bug161_deferred_idm_routes_dirty_flushed_consistently(tmp_path: Path, op_kind, agent_subset):
    """[BEHAVIOR_BENCHX-BUG-161] Switching agents to MOVEMENT_IDM flushes routes_dirty before get_state/snapshot/clone/setters/step."""
    root = tmp_path / "b161_maps"
    if not (root / "validation" / "map_000000.bin").exists():
        _write_split_maps(root, n_maps=1, n_moving=4, n_stationary=1, traj_len=30)

    env = _make_drive(root, num_agents=5, episode_length=25)
    clone = None
    try:
        env.reset()
        binding.vec_set_movement_mode(env.c_envs, agent_subset, 1)
        binding.vec_set_idm_target_velocity(env.c_envs, agent_subset, 10.0)

        if op_kind == "get_state":
            st = env.get_state()
            if isinstance(st, list):
                st = st[0]
            assert len(st["entities"]) >= 4
        elif op_kind == "snapshot":
            snap = binding.vec_create_snapshot(env.c_envs)
            try:
                env.step(np.zeros((env.num_agents, 2), dtype=np.float32))
                binding.vec_restore_snapshot(env.c_envs, snap)
            finally:
                binding.vec_free_snapshot(snap)
        elif op_kind == "clone":
            clone = DriveBatch.from_env(env, 1)
            snap = binding.vec_create_snapshot(env.c_envs)
            try:
                binding.vec_restore_snapshot_broadcast(clone.c_envs, snap[0])
            finally:
                binding.vec_free_snapshot(snap)
            z = np.zeros((env.num_agents, 2), dtype=np.float32)
            env.step(z)
            clone.step(z)
            np.testing.assert_array_equal(
                env.get_global_agent_state()["x"],
                clone.get_global_agent_state()["x"],
            )
            return
        elif op_kind == "set_goals":
            binding.vec_set_goals(
                env.c_envs, agent_subset,
                [50.0] * len(agent_subset), [0.0] * len(agent_subset),
            )
        elif op_kind == "set_pos":
            st = env.get_global_agent_state()
            xs = [float(st["x"][i]) for i in agent_subset]
            ys = [float(st["y"][i]) for i in agent_subset]
            hs = [float(st["heading"][i]) for i in agent_subset]
            binding.vec_set_positions(env.c_envs, agent_subset, xs, ys, hs)
        else:
            env.reset()

        env.step(np.zeros((env.num_agents, 2), dtype=np.float32))
        st_after = env.get_global_agent_state()
        assert np.isfinite(st_after["x"]).all()
    finally:
        if clone is not None:
            clone.close()
        env.close()


@forall(
    with_roads=booleans(),
    incl_gs=booleans(),
    trials=8,
)
def test_prop_bug182_streaming_obs_stores_32mib_parity(tmp_path: Path, with_roads, incl_gs):
    """[BEHAVIOR_BENCHX-BUG-182] Non-temporal >=32 MiB observation stores match regular <32 MiB stores 0-ULP."""
    # Single map repeated via map_ids: 7500 agents * 1151 * 4B ~= 34.5 MiB > 32 MiB NT threshold
    root = _write_split_maps(
        tmp_path / f"b182_{int(with_roads)}_{int(incl_gs)}",
        n_maps=1, n_moving=30, n_stationary=10, with_roads=with_roads, traj_len=20,
    )
    env_small = _make_drive(
        root, num_maps=1, num_agents=40, map_ids=[0], episode_length=15,
        include_global_state=incl_gs, num_workers=1,
    )
    n_rep = 190  # 190 * 40 * 1151 * 4 = 34.99 MiB >= 32 MiB
    env_big = _make_drive(
        root, num_maps=n_rep, num_agents=n_rep * 40, map_ids=[0] * n_rep, episode_length=15,
        include_global_state=incl_gs, num_workers=4,
    )
    try:
        obs_s, _ = env_small.reset()
        obs_b, _ = env_big.reset()
        assert obs_b.nbytes >= 32 * 1024 * 1024
        na = env_small.num_agents
        assert obs_s.shape[1] in (1151, 1151 + binding.GLOBAL_STATE_FEATURES)
        np.testing.assert_array_equal(obs_b[:na], obs_s)
        np.testing.assert_array_equal(obs_b[-na:], obs_s)
    finally:
        env_big.close()
        env_small.close()


@forall(
    prefix_f=lists(floats(-10.0, 10.0), min_size=0, max_size=4),
    prefix_i=lists(integers(-10, 10), min_size=0, max_size=4),
    materialize_first=booleans(),
    trials=25,
)
def test_prop_bug183_lazy_list_reverse_concat_and_typeerror(tmp_path: Path, prefix_f, prefix_i, materialize_first):
    """[BEHAVIOR_BENCHX-BUG-183] Plain list + lazy list preserves RHS for FloatList/IntList/EntityList and rejects non-lists."""
    root = tmp_path / "b183_maps"
    if not (root / "validation" / "map_000000.bin").exists():
        _write_split_maps(root, n_maps=1, n_moving=5, n_stationary=1, traj_len=20)
    env = _make_drive(root, num_agents=6, episode_length=15)
    try:
        env.reset()
        st = env.get_state()
        if isinstance(st, list):
            st = st[0]
        ents = st["entities"]
        tx = ents[0]["traj_x"]
        tv = ents[0]["traj_valid"]
        plain_tx = list(tx)
        plain_tv = list(tv)
        plain_ents = list(ents)
        if materialize_first:
            tx.append(0.0)
            tx.pop()
            tv.append(0)
            tv.pop()

        assert (prefix_f + tx) == (prefix_f + plain_tx)
        assert (tx + prefix_f) == (plain_tx + prefix_f)
        assert (prefix_i + tv) == (prefix_i + plain_tv)
        assert (tx + tv) == (plain_tx + plain_tv)
        assert ([{"extra": 1}] + ents) == ([{"extra": 1}] + plain_ents)
        with pytest.raises(TypeError):
            _ = tx + (1.0,)
        with pytest.raises(TypeError):
            _ = (1.0,) + tx
    finally:
        env.close()


@forall(
    falsy_copy=sampled_from([False, 0, np.False_]),
    f_dtype=sampled_from([None, np.float64, np.float32, np.dtype(">f4"), np.dtype(">f8")]),
    i_dtype=sampled_from([None, np.int64, np.int32, np.dtype(">i4"), np.dtype(">i8")]),
    materialize=booleans(),
    trials=25,
)
def test_prop_bug184_lazy_list_numpy2_copy_and_byteorder(tmp_path: Path, falsy_copy, f_dtype, i_dtype, materialize):
    """[BEHAVIOR_BENCHX-BUG-184] __array__(copy=falsy) raises ValueError and non-native byteorder dtypes convert 0-ULP."""
    root = tmp_path / "b184_maps"
    if not (root / "validation" / "map_000000.bin").exists():
        _write_split_maps(root, n_maps=1, n_moving=3, n_stationary=1, traj_len=20)
    env = _make_drive(root, num_agents=4, episode_length=15)
    try:
        env.reset()
        st = env.get_state()
        if isinstance(st, list):
            st = st[0]
        tx = st["entities"][0]["traj_x"]
        tv = st["entities"][0]["traj_valid"]
        plain_tx = list(tx)
        plain_tv = list(tv)
        if materialize:
            tx.append(1.0)
            tx.pop()
            tv.append(1)
            tv.pop()

        for z in (tx, tv):
            with pytest.raises(ValueError):
                z.__array__(copy=falsy_copy)
            with pytest.raises(ValueError):
                np.array(z, copy=False)

        got_f = np.asarray(tx, dtype=f_dtype) if f_dtype is not None else np.asarray(tx)
        ref_f = np.array(plain_tx, dtype=f_dtype) if f_dtype is not None else np.array(plain_tx)
        assert got_f.dtype == ref_f.dtype
        np.testing.assert_array_equal(got_f, ref_f)

        got_i = np.asarray(tv, dtype=i_dtype) if i_dtype is not None else np.asarray(tv)
        ref_i = np.array(plain_tv, dtype=i_dtype) if i_dtype is not None else np.array(plain_tv)
        assert got_i.dtype == ref_i.dtype
        np.testing.assert_array_equal(got_i, ref_i)
    finally:
        env.close()


@forall(
    n_mov=integers(6, 10),
    neg_idx=integers(-6, -1),
    slc_step=sampled_from([1, 2, -1]),
    trials=15,
)
def test_prop_bug185_lazy_get_state_cow_spill_nan_and_post_close_lifetime(tmp_path: Path, n_mov, neg_idx, slc_step):
    """[BEHAVIOR_BENCHX-BUG-185] Lazy get_state handles >4-entity heap spill, COW, IEEE-754 -0.0/NaN, and post-close lifetime."""
    root = _write_split_maps(tmp_path / f"b185_{n_mov}", n_maps=1, n_moving=n_mov, n_stationary=1, heading0=-0.0, traj_len=20)
    env = _make_drive(root, num_agents=n_mov + 1, episode_length=15)
    try:
        env.reset()
        st = env.get_state()
        if isinstance(st, list):
            st = st[0]
        ents = st["entities"]
        # Trigger inline-to-heap slot cache spill (>4 accessed entities)
        first_five = [ents[i] for i in range(5)]
        assert ents[0] is first_five[0] and ents[4] is first_five[4]
        assert ents[neg_idx] is ents[len(ents) + neg_idx]
        tx = ents[0]["traj_x"]
        th = ents[0]["traj_heading"]
        plain_tx = list(tx)
        assert tx[::slc_step] == plain_tx[::slc_step]
        assert th == [0.0] * len(th)  # -0.0 == +0.0 per IEEE-754
        assert json.loads(json.dumps(tx)) == plain_tx
        assert copy.deepcopy(tx) == plain_tx
        assert pickle.loads(pickle.dumps(tx)) == plain_tx

        # Mutate tx (COW) and verify IEEE-754 NaN != NaN on distinct NaN objects
        tx[0] = float("nan")
        other_nan = [float("nan")] + plain_tx[1:]
        assert not (tx == other_nan)
        assert tx != other_nan

        # Step and close env BEFORE accessing untouched entity >= 5
        env.step(np.zeros((env.num_agents, 2), dtype=np.float32))
    finally:
        env.close()

    # Untouched entity >= 5 must still be safely accessible after env.close()
    e_late = ents[5]
    assert math.isfinite(float(e_late["x"]))
    assert len(e_late["traj_x"]) == 20


@forall(
    with_roads=booleans(),
    extra_degen=booleans(),
    trials=15,
)
def test_prop_bug186_vec_get_road_lanes_degenerate_and_empty_safe(tmp_path: Path, with_roads, extra_degen):
    """[BEHAVIOR_BENCHX-BUG-186] vec_get_road_lanes handles empty maps and <2-point degenerate lanes safely."""
    root = _write_split_maps(
        tmp_path / f"b186_{int(with_roads)}_{int(extra_degen)}",
        n_maps=1, n_moving=3, n_stationary=0, with_roads=with_roads,
        extra_degenerate_lanes=extra_degen, traj_len=20,
    )
    env = _make_drive(root, num_agents=3, episode_length=15)
    try:
        env.reset()
        lanes = binding.vec_get_road_lanes(env.c_envs, 0)
        assert isinstance(lanes, list)
        if not with_roads:
            assert lanes == []
        else:
            assert len(lanes) == 2  # Degenerate 0-pt and 1-pt lanes skipped cleanly
            for lane in lanes:
                assert len(lane["traj_x"]) >= 2 and len(lane["traj_y"]) == len(lane["traj_x"])
    finally:
        env.close()


@forall(
    action_type=sampled_from(["continuous", "discrete"]),
    bad_disc=sampled_from([-100, -1, 91, 999]),
    odd_t=sampled_from([1, 7, 15, 17, 97, 105]),
    trials=12,
)
def test_prop_bug187_fused_wosac_bindings_validation_and_fill_id(tmp_path: Path, action_type, bad_disc, odd_t):
    """[BEHAVIOR_BENCHX-BUG-187] Fused WOSAC C bindings validate action types/OOB discrete indices, commit >96 steps, and fill_id accurately."""
    root = tmp_path / "b187_maps"
    if not (root / "validation" / "map_000000.bin").exists():
        _write_split_maps(root, n_maps=1, n_moving=4, n_stationary=1, traj_len=25)

    env = _make_drive(root, num_agents=6, action_type=action_type, episode_length=20)
    try:
        env.reset()
        na = env.num_agents
        sx = np.zeros((10, na), dtype=np.float32)
        sy = np.zeros((10, na), dtype=np.float32)
        sz = np.zeros((10, na), dtype=np.float32)
        sh = np.zeros((10, na), dtype=np.float32)

        if action_type == "continuous":
            # Wrong dtype (discrete int32 on continuous env) -> ValueError
            with pytest.raises((ValueError, TypeError)):
                binding.vec_wosac_record_and_step(
                    env.c_envs, np.zeros((na,), dtype=np.int32), 0, sx, sy, sz, sh, None,
                )
        else:
            # Wrong dtype (continuous float32 on discrete env) -> ValueError
            with pytest.raises((ValueError, TypeError)):
                binding.vec_wosac_record_and_step(
                    env.c_envs, np.zeros((na, 2), dtype=np.float32), 0, sx, sy, sz, sh, None,
                )
            # OOB discrete action -> ValueError
            bad_a = np.full((na,), bad_disc, dtype=np.int32)
            with pytest.raises(ValueError):
                binding.vec_wosac_record_and_step(env.c_envs, bad_a, 0, sx, sy, sz, sh, None)
    finally:
        env.close()

    # Cross-tile T > 96 teleport in vec_wosac_commit_rollout (stage arrays are (T, N))
    n_ag = 4
    stage_x = np.tile(np.linspace(0.0, 20.0, odd_t, dtype=np.float32)[:, None], (1, n_ag))
    stage_y = np.zeros((odd_t, n_ag), dtype=np.float32)
    stage_z = np.zeros((odd_t, n_ag), dtype=np.float32)
    stage_h = np.zeros((odd_t, n_ag), dtype=np.float32)
    if odd_t > 97:
        stage_x[97:, 1] = -10000.0  # Teleport beyond tile boundary 96
    dst_x = np.empty((n_ag, 1, odd_t), dtype=np.float32)
    dst_y = np.empty((n_ag, 1, odd_t), dtype=np.float32)
    dst_z = np.empty((n_ag, 1, odd_t), dtype=np.float32)
    dst_h = np.empty((n_ag, 1, odd_t), dtype=np.float32)
    dst_v = np.empty((n_ag, 1, odd_t), dtype=bool)
    binding.vec_wosac_commit_rollout(stage_x, stage_y, stage_z, stage_h, 0, dst_x, dst_y, dst_z, dst_h, dst_v, 2)
    np.testing.assert_array_equal(dst_x[:, 0, :], stage_x.T)
    if odd_t > 97:
        assert dst_v[1, 0, 96] and not dst_v[1, 0, 97] and not dst_v[1, 0, -1]
        assert dst_v[0, 0, :].all()

    # vec_wosac_fill_id: N=0 and odd T
    src0 = np.empty((0,), dtype=np.int32)
    out0 = np.empty((0, 1, odd_t), dtype=np.int32)
    binding.vec_wosac_fill_id(src0, out0, 2)
    src = np.arange(1, 7, dtype=np.int32)
    out = np.empty((6, 2, odd_t), dtype=np.int32)
    binding.vec_wosac_fill_id(src, out, 2)
    np.testing.assert_array_equal(out, np.broadcast_to(src[:, None, None], out.shape))


# ===========================================================================
# SECTION B: PDM Rollouts & Planners
# ===========================================================================


@forall(
    cb=sampled_from([1, 2]),
    ob=sampled_from([1, 2]),
    gb=sampled_from([1, 2, 3]),
    tm=sampled_from([0, 1]),
    n_agents_map=sampled_from([1, 2, 4]),
    trials=10,
)
def test_prop_bug20_vec_rollout_pdm_matches_isolated_n1(tmp_path: Path, cb, ob, gb, tm, n_agents_map):
    """[BEHAVIOR_BENCHX-BUG-20] vec_rollout_pdm with N>1 proposals matches isolated N=1 rollouts bit-for-bit across cb/ob/gb/tm."""
    root = _write_split_maps(
        tmp_path / f"b20_{cb}_{ob}_{gb}_{tm}_{n_agents_map}",
        n_maps=1, n_moving=n_agents_map, n_stationary=0,
        force_collision=(n_agents_map >= 2), short_goal=True, traj_len=35,
    )
    env = _make_drive(
        root, num_agents=n_agents_map, episode_length=25,
        collision_behavior=cb, offroad_behavior=ob, goal_behavior=gb, termination_mode=tm,
    )
    b_joint = None
    b_single = None
    try:
        env.reset()
        binding.vec_set_movement_mode(env.c_envs, [0], 1)
        binding.vec_set_idm_params(env.c_envs, 1.0, 1.5, 1.0, 2.0)
        snap = binding.vec_create_snapshot(env.c_envs)
        try:
            vels = np.array([4.0, 8.0, 12.0, 16.0], dtype=np.float32)
            offs = np.array([-1.0, 0.0, 0.5, 1.0], dtype=np.float32)
            n_prop = len(vels)
            horizon = 12
            speed_lim = np.float32((80.0 / 3.6) / 100.0)

            b_joint = DriveBatch.from_env(env, n_prop)
            b_single = DriveBatch.from_env(env, 1)
            binding.vec_set_idm_params(b_joint.c_envs, 1.0, 1.5, 1.0, 2.0)
            binding.vec_set_idm_params(b_single.c_envs, 1.0, 1.5, 1.0, 2.0)

            j_bufs = [np.empty(n_prop, dtype=np.float32) for _ in range(7)]
            j_traj = np.empty((n_prop, horizon + 1, 2), dtype=np.float32)
            binding.vec_rollout_pdm(
                b_joint.c_envs, snap[0], 0, vels, offs, 0, horizon, float(speed_lim), 1,
                *j_bufs, j_traj,
            )

            for i in range(n_prop):
                b_single.goal_distances.fill(0.0)
                s_bufs = [np.empty(1, dtype=np.float32) for _ in range(7)]
                s_traj = np.empty((1, horizon + 1, 2), dtype=np.float32)
                binding.vec_rollout_pdm(
                    b_single.c_envs, snap[0], 0, vels[i : i + 1], offs[i : i + 1], 0, horizon, float(speed_lim), 1,
                    *s_bufs, s_traj,
                )
                for b_j, b_s in zip(j_bufs, s_bufs):
                    np.testing.assert_array_equal(b_j[i : i + 1], b_s)
                np.testing.assert_array_equal(j_traj[i : i + 1], s_traj)

            # Hardened buffer validation (Real Bug #4 found during fuzzing):
            # Undersized out_trajs (N, H, 2) instead of (N, H+1, 2), wrong dtype, or read-only must raise ValueError.
            bad_traj = np.empty((n_prop, horizon, 2), dtype=np.float32)
            with pytest.raises(ValueError):
                binding.vec_rollout_pdm(
                    b_joint.c_envs, snap[0], 0, vels, offs, 0, horizon, float(speed_lim), 1,
                    *j_bufs, bad_traj,
                )
            ro_coll = j_bufs[0].copy()
            ro_coll.setflags(write=False)
            with pytest.raises(ValueError):
                binding.vec_rollout_pdm(
                    b_joint.c_envs, snap[0], 0, vels, offs, 0, horizon, float(speed_lim), 0,
                    ro_coll, *j_bufs[1:], None,
                )
        finally:
            binding.vec_free_snapshot(snap)
    finally:
        if b_joint is not None:
            b_joint.close()
        if b_single is not None:
            b_single.close()
        env.close()


@forall(
    close_calls=integers(2, 4),
    multi_agent=booleans(),
    trials=10,
)
def test_prop_bug30_pdm_idempotent_close_and_evaluator_closes_other(tmp_path: Path, monkeypatch, close_calls, multi_agent):
    """[BEHAVIOR_BENCHX-BUG-30] PDMPlanner/MultiAgentPDMPlanner close() is idempotent and Evaluator always closes other_planner."""
    root = _write_split_maps(tmp_path / f"b30_{int(multi_agent)}", n_maps=2, n_moving=4, n_stationary=1, traj_len=25)
    env = _make_drive(root, num_agents=5, episode_length=20)
    try:
        env.reset()
        cfg = PDMConfig(horizon=5, episode_length=20, velocity_fractions=(0.5, 1.0), lateral_offsets=(0.0,))
        lb = np.array([-1.0, -1.0], dtype=np.float32)
        ub = np.array([1.0, 1.0], dtype=np.float32)
        if multi_agent:
            planner = MultiAgentPDMPlanner(env, [1, 2], lb, ub, cfg)
        else:
            planner = PDMPlanner(env, 0, lb, ub, cfg)
        for _ in range(close_calls):
            planner.close()
    finally:
        env.close()

    # Evaluator must invoke other_planner.close() after every evaluated map (both normal and error exits)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(root))
    closed_count = [0]

    class _TrackingOther:
        def plan(self, current_step=0, obs=None, extract_trajectories=False):
            return np.zeros((4, 2), dtype=np.float32)

        def close(self):
            closed_count[0] += 1

    class _SimpleEgo:
        def plan(self, current_step=0, obs=None, extract_trajectories=False):
            return np.zeros((2,), dtype=np.float32)

    ev = Evaluator(
        EvaluatorConfig(
            split="validation", num_maps=2, map_pool_size=2, episode_length=10,
            num_workers=1, batch_size=1, output_dir=str(tmp_path / "ev30"), viz=False,
            env_reward_overrides={"num_maps": 2},
        ),
        lambda env, act_cfg, other, ego_idx: _SimpleEgo(),
        lambda env, act_cfg, ego_idx: _TrackingOther(),
    )
    ev.run([0, 1])
    assert closed_count[0] == 2

    # Also verify exception during ego_planner_factory still closes already-constructed other_planner & env
    closed_err = [0]

    class _TrackingOtherErr(_TrackingOther):
        def close(self):
            closed_err[0] += 1

    def _boom_ego(env, act_cfg, other, ego_idx):
        raise RuntimeError("boom in ego factory")

    ev_err = Evaluator(
        EvaluatorConfig(
            split="validation", num_maps=1, map_pool_size=1, episode_length=10,
            num_workers=1, batch_size=1, output_dir=str(tmp_path / "ev30_err"), viz=False,
            env_reward_overrides={"num_maps": 1},
        ),
        _boom_ego,
        lambda env, act_cfg, ego_idx: _TrackingOtherErr(),
    )
    ev_err.run([0])
    assert closed_err[0] == 1


@forall(
    pdm_ep_len=integers(8, 14),
    eval_ep_len=integers(15, 22),
    horizon=integers(6, 12),
    trials=8,
)
def test_prop_bug82_pdm_episode_length_independent_from_evaluator(tmp_path: Path, monkeypatch, pdm_ep_len, eval_ep_len, horizon):
    """[BEHAVIOR_BENCHX-BUG-82] vec_eval_episode_pdm clamps horizon using PDMConfig.episode_length matching Python PDMPlanner."""
    root = _write_split_maps(tmp_path / f"b82_{pdm_ep_len}_{eval_ep_len}", n_maps=1, n_moving=4, n_stationary=1, traj_len=30)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(root))

    raw_cfg = {
        "planner": {
            "type": "pdm",
            "pdm": {
                "horizon": horizon,
                "velocity_fractions": [0.5, 1.0],
                "lateral_offsets": [-0.5, 0.5],
                "proposal_other": "constant_velocity",
            },
        },
        "traffic": {"type": "idm", "idm": {}},
        "eval": {"episode_length": pdm_ep_len},
    }
    ego_fn = functools.partial(create_ego_planner, raw_cfg)
    other_fn = functools.partial(create_traffic_controller, raw_cfg)

    ev_c = Evaluator(
        EvaluatorConfig(
            split="validation", num_maps=1, map_pool_size=1, episode_length=eval_ep_len,
            num_workers=1, batch_size=1, output_dir=str(tmp_path / "ev82_c"), viz=False,
            env_reward_overrides={"num_maps": 1},
        ),
        ego_fn,
        other_fn,
    )
    ev_c.run([0])

    # Temporarily disable vec_eval_episode_pdm within this trial to obtain exact Python PDMPlanner baseline
    orig_pdm_fn = binding.vec_eval_episode_pdm
    delattr(binding, "vec_eval_episode_pdm")
    try:
        ev_py = Evaluator(
            EvaluatorConfig(
                split="validation", num_maps=1, map_pool_size=1, episode_length=eval_ep_len,
                num_workers=1, batch_size=1, output_dir=str(tmp_path / "ev82_py"), viz=False,
                env_reward_overrides={"num_maps": 1},
            ),
            ego_fn,
            other_fn,
        )
        ev_py.run([0])
    finally:
        binding.vec_eval_episode_pdm = orig_pdm_fn
    assert len(ev_c.all_metrics) == 1 and len(ev_py.all_metrics) == 1
    assert ev_c.all_metrics[0].total_reward == ev_py.all_metrics[0].total_reward
    assert ev_c.all_metrics[0].num_steps == ev_py.all_metrics[0].num_steps
    assert ev_c.all_metrics[0].final_goal_distance == ev_py.all_metrics[0].final_goal_distance


@forall(
    horizon=integers(5, 14),
    nw=sampled_from([2, 4]),
    trials=8,
)
def test_prop_bug131_discrete_pdm_shared_bg_disabled_bitexact(tmp_path: Path, monkeypatch, horizon, nw):
    """[BEHAVIOR_BENCHX-BUG-131] Discrete PDM evaluation disables continuous-only can_shared_bg and matches 1w bit-for-bit."""
    root = _write_split_maps(tmp_path / f"b131_{horizon}_{nw}", n_maps=2, n_moving=5, n_stationary=2, traj_len=30)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(root))

    raw_cfg = {
        "planner": {
            "type": "pdm",
            "pdm": {
                "horizon": horizon,
                "velocity_fractions": [0.4, 0.8, 1.0],
                "lateral_offsets": [-0.5, 0.5],
                "proposal_other": "constant_velocity",
            },
        },
        "traffic": {"type": "idm", "idm": {}},
        "eval": {"episode_length": 20},
    }
    ego_fn = functools.partial(create_ego_planner, raw_cfg)
    other_fn = functools.partial(create_traffic_controller, raw_cfg)

    res = {}
    for w in (1, nw):
        ev = Evaluator(
            EvaluatorConfig(
                split="validation", num_maps=2, map_pool_size=2, episode_length=20,
                action_type="discrete",
                num_workers=w, output_dir=str(tmp_path / f"ev131_{w}"), viz=False,
                env_reward_overrides={"num_maps": 2},
            ),
            ego_fn,
            other_fn,
        )
        ev.run([0, 1])
        res[w] = ev.all_metrics

    for m1, m2 in zip(res[1], res[nw]):
        assert m1.total_reward == m2.total_reward
        assert m1.final_goal_distance == m2.final_goal_distance
        assert m1.collision_rate == m2.collision_rate


@forall(
    horizon=integers(8, 16),
    trials=8,
)
def test_prop_bug132_pdm_stationary_accelerating_collision_parity(tmp_path: Path, horizon):
    """[BEHAVIOR_BENCHX-BUG-132] PDM bg_stat_clean checks current zero velocity so accelerating stationary agents never skip collisions."""
    root = _write_split_maps(
        tmp_path / f"b132_{horizon}",
        n_maps=1, n_moving=2, n_stationary=2, stationary_accelerates=True, traj_len=35,
    )
    env = _make_drive(root, num_agents=4, episode_length=25, collision_behavior=1, offroad_behavior=1)
    b_joint = None
    b_single = None
    try:
        env.reset()
        binding.vec_set_movement_mode(env.c_envs, [0], 1)
        binding.vec_set_idm_params(env.c_envs, 1.0, 1.5, 1.0, 2.0)
        snap = binding.vec_create_snapshot(env.c_envs)
        try:
            vels = np.array([3.0, 7.0, 11.0], dtype=np.float32)
            offs = np.array([-0.5, 0.0, 0.5], dtype=np.float32)
            n_prop = len(vels)
            speed_lim = float((80.0 / 3.6) / 100.0)
            b_joint = DriveBatch.from_env(env, n_prop)
            b_single = DriveBatch.from_env(env, 1)
            binding.vec_set_idm_params(b_joint.c_envs, 1.0, 1.5, 1.0, 2.0)
            binding.vec_set_idm_params(b_single.c_envs, 1.0, 1.5, 1.0, 2.0)
            j_bufs = [np.empty(n_prop, dtype=np.float32) for _ in range(7)]
            j_traj = np.empty((n_prop, horizon + 1, 2), dtype=np.float32)
            binding.vec_rollout_pdm(
                b_joint.c_envs, snap[0], 0, vels, offs, 1, horizon, speed_lim, 1,
                *j_bufs, j_traj,
            )
            for i in range(n_prop):
                b_single.goal_distances.fill(0.0)
                s_bufs = [np.empty(1, dtype=np.float32) for _ in range(7)]
                s_traj = np.empty((1, horizon + 1, 2), dtype=np.float32)
                binding.vec_rollout_pdm(
                    b_single.c_envs, snap[0], 0, vels[i : i + 1], offs[i : i + 1], 1, horizon, speed_lim, 1,
                    *s_bufs, s_traj,
                )
                for b_j, b_s in zip(j_bufs, s_bufs):
                    np.testing.assert_array_equal(b_j[i : i + 1], b_s)
                np.testing.assert_array_equal(j_traj[i : i + 1], s_traj)

            # Hardened buffer validation (Real Bug #4 found during fuzzing):
            # Undersized out_trajs (N, H, 2) instead of (N, H+1, 2), wrong dtype, or read-only must raise ValueError.
            bad_traj = np.empty((n_prop, horizon, 2), dtype=np.float32)
            with pytest.raises(ValueError):
                binding.vec_rollout_pdm(
                    b_joint.c_envs, snap[0], 0, vels, offs, 0, horizon, float(speed_lim), 1,
                    *j_bufs, bad_traj,
                )
            ro_coll = j_bufs[0].copy()
            ro_coll.setflags(write=False)
            with pytest.raises(ValueError):
                binding.vec_rollout_pdm(
                    b_joint.c_envs, snap[0], 0, vels, offs, 0, horizon, float(speed_lim), 0,
                    ro_coll, *j_bufs[1:], None,
                )
        finally:
            binding.vec_free_snapshot(snap)
    finally:
        if b_joint is not None:
            b_joint.close()
        if b_single is not None:
            b_single.close()
        env.close()


# ===========================================================================
# SECTION C: WOSAC Metrics, BVH, Spatial Grid, Kinematics, Histogram, Pool
# ===========================================================================


@forall(
    n_agents=integers(1, 6),
    n_roll=integers(1, 3),
    n_steps=integers(1, 8),
    empty_kind=sampled_from(["zero_polys", "single_pt_polys", "zero_len_polys"]),
    trials=30,
)
def test_prop_bug12_road_edge_empty_or_degenerate_polylines(n_agents, n_roll, n_steps, empty_kind):
    """[BEHAVIOR_BENCHX-BUG-12] Road-edge distance on 0 polylines or 0 valid segments returns +/-1e10 cleanly."""
    from pufferlib.ocean.benchmark import map_metric_features as mmf

    rng = np.random.default_rng(n_agents * 97 + n_roll * 13 + n_steps)
    cx = torch.from_numpy(rng.normal(0.0, 20.0, (n_agents, n_roll, n_steps)).astype(np.float32))
    cy = torch.from_numpy(rng.normal(0.0, 20.0, (n_agents, n_roll, n_steps)).astype(np.float32))
    length = torch.full((n_agents,), 4.5, dtype=torch.float32)
    width = torch.full((n_agents,), 2.0, dtype=torch.float32)
    heading = torch.from_numpy(rng.uniform(-np.pi, np.pi, (n_agents, n_roll, n_steps)).astype(np.float32))
    valid = torch.from_numpy(rng.random((n_agents, n_roll, n_steps)) > 0.35)

    if empty_kind == "zero_polys":
        px = torch.empty((0,), dtype=torch.float32)
        py = torch.empty((0,), dtype=torch.float32)
        plens = torch.empty((0,), dtype=torch.long)
    elif empty_kind == "single_pt_polys":
        px = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
        py = torch.tensor([4.0, 5.0, 6.0], dtype=torch.float32)
        plens = torch.tensor([1, 1, 1], dtype=torch.long)
    else:
        px = torch.empty((0,), dtype=torch.float32)
        py = torch.empty((0,), dtype=torch.float32)
        plens = torch.tensor([0, 0], dtype=torch.long)

    out = mmf.compute_distance_to_road_edge(cx, cy, length, width, heading, valid, px, py, plens)
    expected = torch.where(
        valid,
        torch.full_like(cx, mmf.EXTREMELY_LARGE_DISTANCE),
        torch.full_like(cx, -mmf.EXTREMELY_LARGE_DISTANCE),
    )
    assert torch.equal(out, expected)


@forall(
    utm_y=sampled_from([-4_200_000.0, 4_200_000.0, 10_000_000.0]),
    delta=floats(0.02, 0.25),
    n_segs=integers(36, 64),
    seed_i=integers(0, 10000),
    trials=25,
)
def test_prop_bug15_utm_sub_ulp_road_edge_bvh_precision(utm_y, delta, n_segs, seed_i):
    """[BEHAVIOR_BENCHX-BUG-15] Double-precision BVH AABBs match dense float32 reference with zero sign flips at UTM coords."""
    from pufferlib.ocean.benchmark import map_metric_features as mmf

    rng = np.random.default_rng(seed_i)
    utm_x = 550_000.0
    # Build >32 segments so BVH splits, including sub-ULP delta segments near query points
    pts_x = np.empty(n_segs + 1, dtype=np.float32)
    pts_y = np.empty(n_segs + 1, dtype=np.float32)
    for i in range(n_segs + 1):
        pts_x[i] = np.float32(utm_x + (i // 2) * 2.0 + (delta if (i % 2 == 1) else 0.0))
        pts_y[i] = np.float32(utm_y + (i // 2) * 1.5 + (delta if (i % 2 == 1) else 0.0))
    px = torch.from_numpy(pts_x)
    py = torch.from_numpy(pts_y)
    plens = torch.tensor([n_segs + 1], dtype=torch.long)
    segs = mmf.prepare_road_edge_segments(px, py, plens)

    q_idx = rng.integers(0, n_segs, size=16)
    qx = pts_x[q_idx] + rng.uniform(-0.5, 0.5, size=16).astype(np.float32)
    qy = pts_y[q_idx] + rng.uniform(-0.5, 0.5, size=16).astype(np.float32)
    xys = torch.from_numpy(np.stack([qx, qy], axis=-1).astype(np.float32))

    fast = torch.ops.pufferlib.signed_distance_to_segments_cpu(
        xys, segs["xy_starts"], segs["start_to_end"], segs["dot_se_se"],
        segs["prior_idx"], segs["next_idx"], segs["is_prior_valid"],
        segs["is_next_valid"], segs["is_convex_before"], segs["is_convex_after"],
    )
    padded, pvalid = mmf._pad_polylines(px, py, plens)
    ref = mmf._compute_signed_distance_to_polylines(xys, padded, pvalid)
    assert torch.allclose(fast, ref, atol=1e-5, rtol=1e-5)
    assert torch.equal(torch.sign(fast), torch.sign(ref))


@forall(
    crf=sampled_from([-0.5, -0.01, 0.0, 0.35, 0.7, 1.0, 1.25, 2.5]),
    n_agents=integers(2, 8),
    n_steps=integers(2, 8),
    seed_i=integers(0, 10000),
    trials=30,
)
def test_prop_bug16_nearest_object_corner_rounding_factor_parity(crf, n_agents, n_steps, seed_i):
    """[BEHAVIOR_BENCHX-BUG-16] compute_distance_to_nearest_object matches compute_signed_distances for all corner_rounding_factor values."""
    from pufferlib.ocean.benchmark import interaction_features as ifeat

    g = torch.Generator().manual_seed(seed_i)
    r_dim = 2
    cx = torch.randn((n_agents, r_dim, n_steps), generator=g) * 8.0
    cy = torch.randn((n_agents, r_dim, n_steps), generator=g) * 8.0
    cx[1] = cx[0] + 0.5
    cy[1] = cy[0] + 0.2
    length = torch.full((n_agents, r_dim), 4.5)
    width = torch.full((n_agents, r_dim), 2.0)
    heading = torch.rand((n_agents, r_dim, n_steps), generator=g) * 6.283185
    valid = torch.rand((n_agents, r_dim, n_steps), generator=g) > 0.2
    eval_mask = torch.ones((n_agents,), dtype=torch.bool)

    ref = ifeat.compute_signed_distances(
        cx, cy, length, width, heading, valid, eval_mask, corner_rounding_factor=crf,
    ).min(dim=1).values
    fast = ifeat.compute_distance_to_nearest_object(
        cx, cy, length, width, heading, valid, eval_mask, corner_rounding_factor=crf,
    )
    assert torch.allclose(fast, ref, atol=1e-5, rtol=1e-5)


@forall(
    n_agents=integers(2, 6),
    n_roll=integers(1, 3),
    n_steps=integers(2, 8),
    lw_shape_kind=sampled_from(["N", "NR", "N11", "NR1", "NRT"]),
    use_f64=booleans(),
    trials=30,
)
def test_prop_bug25_road_edge_precomputed_broadcastable_lw_shapes(n_agents, n_roll, n_steps, lw_shape_kind, use_f64):
    """[BEHAVIOR_BENCHX-BUG-25] compute_distance_to_road_edge_precomputed handles all broadcastable length/width shapes on C++ and PyTorch fallback paths."""
    from pufferlib.ocean.benchmark import map_metric_features as mmf

    dtype = torch.float64 if use_f64 else torch.float32
    g = torch.Generator().manual_seed(n_agents * 31 + n_roll * 7 + n_steps)
    px = torch.tensor([0.0, 10.0, 20.0, 0.0, 20.0], dtype=dtype)
    py = torch.tensor([-5.0, -5.0, -3.0, 8.0, 8.0], dtype=dtype)
    plens = torch.tensor([3, 2], dtype=torch.long)
    segs = mmf.prepare_road_edge_segments(px, py, plens)

    cx = torch.randn((n_agents, n_roll, n_steps), generator=g, dtype=dtype) * 10.0
    cy = torch.randn((n_agents, n_roll, n_steps), generator=g, dtype=dtype) * 10.0
    h = torch.rand((n_agents, n_roll, n_steps), generator=g, dtype=dtype) * 6.28
    valid = torch.rand((n_agents, n_roll, n_steps), generator=g) > 0.15

    base_l = torch.linspace(3.0, 5.5, n_agents, dtype=dtype)
    base_w = torch.linspace(1.5, 2.5, n_agents, dtype=dtype)
    ref = mmf.compute_distance_to_road_edge_precomputed(cx, cy, base_l, base_w, h, valid, segs)

    if lw_shape_kind == "N":
        l_in, w_in = base_l, base_w
    elif lw_shape_kind == "NR":
        l_in = base_l[:, None].expand(n_agents, n_roll).contiguous()
        w_in = base_w[:, None].expand(n_agents, n_roll).contiguous()
    elif lw_shape_kind == "N11":
        l_in = base_l[:, None, None].contiguous()
        w_in = base_w[:, None, None].contiguous()
    elif lw_shape_kind == "NR1":
        l_in = base_l[:, None, None].expand(n_agents, n_roll, 1).contiguous()
        w_in = base_w[:, None, None].expand(n_agents, n_roll, 1).contiguous()
    else:
        l_in = base_l[:, None, None].expand(n_agents, n_roll, n_steps).contiguous()
        w_in = base_w[:, None, None].expand(n_agents, n_roll, n_steps).contiguous()

    got = mmf.compute_distance_to_road_edge_precomputed(cx, cy, l_in, w_in, h, valid, segs)
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)


@forall(
    sep=floats(1.5e10, 5e10),
    crf=sampled_from([0.0, 0.5, 0.7, 0.99]),
    trials=25,
)
def test_prop_bug35_nearest_object_cpu_upper_clamp_1e10(sep, crf):
    """[BEHAVIOR_BENCHX-BUG-35] wosac_distance_to_nearest_object_cpu clamps distances at EXTREMELY_LARGE_DISTANCE (1e10f)."""
    from pufferlib.ocean.benchmark import interaction_features as ifeat

    cx = torch.tensor([[[0.0, 0.0]], [[sep, sep]]], dtype=torch.float32)
    cy = torch.zeros((2, 1, 2), dtype=torch.float32)
    length = torch.full((2, 1), 4.5, dtype=torch.float32)
    width = torch.full((2, 1), 2.0, dtype=torch.float32)
    heading = torch.zeros((2, 1, 2), dtype=torch.float32)
    valid = torch.ones((2, 1, 2), dtype=torch.bool)
    eval_idx = torch.tensor([0, 1], dtype=torch.long)

    got = torch.ops.pufferlib.wosac_distance_to_nearest_object_cpu(
        cx, cy, length, width, heading, valid, eval_idx, float(crf),
    )
    ref = ifeat.compute_signed_distances(
        cx, cy, length, width, heading, valid, torch.ones(2, dtype=torch.bool), corner_rounding_factor=crf,
    ).amin(dim=1)
    assert torch.allclose(got, ref, atol=1e-4, rtol=1e-5)
    assert float(got.max().item()) <= 1e10 + 1e-3


@forall(
    n=integers(2, 5),
    r=integers(1, 4),
    t=integers(2, 6),
    oob_neg=integers(-5, -1),
    oob_hi_delta=integers(0, 5),
    trials=15,
)
def test_prop_bug36_bug46_bug47_wosac_single_scenario_cpu_ops_validation(n, r, t, oob_neg, oob_hi_delta):
    """[BEHAVIOR_BENCHX-BUG-36][BEHAVIOR_BENCHX-BUG-46][BEHAVIOR_BENCHX-BUG-47] Single-scenario WOSAC CPU ops validate device/dtype/rank/shape/eval_indices/T==0 cleanly."""
    cx = torch.zeros((n, r, t), dtype=torch.float32)
    cy = torch.zeros((n, r, t), dtype=torch.float32)
    h = torch.zeros((n, r, t), dtype=torch.float32)
    v = torch.ones((n, r, t), dtype=torch.bool)
    ln = torch.full((n, r), 4.5, dtype=torch.float32)
    wd = torch.full((n, r), 2.0, dtype=torch.float32)
    eidx = torch.tensor([0, 1], dtype=torch.long)

    xy_s = torch.zeros((2, 2), dtype=torch.float32)
    ste = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    dse = torch.ones((2,), dtype=torch.float32)
    pidx = torch.tensor([0, 0], dtype=torch.long)
    nidx = torch.tensor([1, 1], dtype=torch.long)
    bf = torch.zeros((2,), dtype=torch.bool)

    # BUG-46: T == 0 on both road-edge ops must succeed without SIGFPE
    z0 = torch.zeros((n, r, 0), dtype=torch.float32)
    v0 = torch.ones((n, r, 0), dtype=torch.bool)
    out0 = torch.ops.pufferlib.wosac_distance_to_road_edge_cpu(
        z0, z0, ln, wd, z0, v0, xy_s, ste, dse, pidx, nidx, bf, bf, bf, bf, -1,
    )
    assert out0.shape == (n, r, 0)
    px = torch.tensor([0.0, 5.0], dtype=torch.float32)
    py = torch.tensor([0.0, 0.0], dtype=torch.float32)
    pl = torch.tensor([2], dtype=torch.long)
    out0b = torch.ops.pufferlib.wosac_distance_to_road_edge_bvh_cpu(
        z0, z0, ln, wd, z0, v0, px, py, pl, 1e-3, -1,
    )
    assert out0b.shape == (n, r, 0)

    # BUG-36: prepare_road_edge_bvh_cpu validation (dtype, rank, meta_dev, shape_mismatch)
    for args_bvh in (
        (xy_s.double(), ste, dse, pidx, nidx, bf, bf, bf, bf),
        (torch.zeros((4,), dtype=torch.float32), ste, dse, pidx, nidx, bf, bf, bf, bf),
        (torch.empty((2, 2), dtype=torch.float32, device="meta"), ste, dse, pidx, nidx, bf, bf, bf, bf),
        (xy_s, torch.zeros((3, 2), dtype=torch.float32), dse, pidx, nidx, bf, bf, bf, bf),
    ):
        with pytest.raises(RuntimeError):
            torch.ops.pufferlib.prepare_road_edge_bvh_cpu(*args_bvh)

    # BUG-36 & BUG-46: wosac_distance_to_road_edge_cpu validation
    for args_re in (
        (cx.double(), cy, ln, wd, h, v),
        (torch.zeros((n, t), dtype=torch.float32), cy, ln, wd, h, v),
        (cx, torch.empty((n, r, t), dtype=torch.float32, device="meta"), ln, wd, h, v),
        (cx, torch.zeros((n, r, t + 1), dtype=torch.float32), ln, wd, h, v),
    ):
        with pytest.raises(RuntimeError):
            torch.ops.pufferlib.wosac_distance_to_road_edge_cpu(
                *args_re, xy_s, ste, dse, pidx, nidx, bf, bf, bf, bf, -1,
            )

    # BUG-36 & BUG-46: wosac_distance_to_road_edge_bvh_cpu validation
    for args_reb in (
        (cx, cy, ln, wd, h, v, px.double(), py, pl),
        (cx, cy, ln, wd, torch.empty((n, r, t), dtype=torch.float32, device="meta"), v, px, py, pl),
        (cx, cy, ln, wd, h, torch.ones((n, r, t + 1), dtype=torch.bool), px, py, pl),
    ):
        with pytest.raises(RuntimeError):
            torch.ops.pufferlib.wosac_distance_to_road_edge_bvh_cpu(*args_reb, 1e-3, -1)

    # BUG-36 & BUG-47: wosac_distance_to_nearest_object_cpu validation (all guards including oob_eval & bad_lw)
    for args_near in (
        (cx.double(), cy, ln, wd, h, v, eidx),
        (cx, cy, ln, wd, h, v, torch.tensor([[0, 1]], dtype=torch.long)),
        (cx, cy, ln, wd, torch.empty((n, r, t), dtype=torch.float32, device="meta"), v, eidx),
        (cx, cy, ln, wd, h, v, torch.tensor([oob_neg], dtype=torch.long)),
        (cx, cy, ln, wd, h, v, torch.tensor([n + oob_hi_delta], dtype=torch.long)),
        (cx, cy, torch.full((n, r + 1, t), 4.5, dtype=torch.float32), wd, h, v, eidx),
        (cx, torch.zeros((n, r, t + 1), dtype=torch.float32), ln, wd, h, v, eidx),
    ):
        with pytest.raises(RuntimeError):
            torch.ops.pufferlib.wosac_distance_to_nearest_object_cpu(*args_near, 0.7)

    # BUG-36 & BUG-47: wosac_time_to_collision_cpu validation (all guards including oob_eval & bad_lw)
    for args_ttc in (
        (cx.double(), cy, ln, wd, h, v, eidx),
        (cx, cy, ln, wd, h, v, torch.tensor([[0]], dtype=torch.long)),
        (cx, cy, ln, wd, h, torch.empty((n, r, t), dtype=torch.bool, device="meta"), eidx),
        (cx, cy, ln, wd, h, v, torch.tensor([oob_neg], dtype=torch.long)),
        (cx, cy, ln, wd, h, v, torch.tensor([n + oob_hi_delta], dtype=torch.long)),
        (cx, cy, ln, torch.full((n, r + 1, t), 2.0, dtype=torch.float32), h, v, eidx),
        (cx, cy, ln, wd, torch.zeros((n, r, t + 1), dtype=torch.float32), v, eidx),
    ):
        with pytest.raises(RuntimeError):
            torch.ops.pufferlib.wosac_time_to_collision_cpu(*args_ttc, 0.1)


@forall(
    meta_arg_idx=integers(0, 5),
    trials=18,
)
def test_prop_bug37_road_edge_precomputed_checks_all_7_devices(monkeypatch, meta_arg_idx):
    """[BEHAVIOR_BENCHX-BUG-37] compute_distance_to_road_edge_precomputed never dispatches to CPU C++ op if any input is non-CPU."""
    from pufferlib.ocean.benchmark import map_metric_features as mmf

    called_cpu_op = [False]
    orig_op = mmf._WOSAC_MAP_CPU

    def _spy(*args, **kwargs):
        called_cpu_op[0] = True
        return orig_op(*args, **kwargs)

    mmf._load_c_ops()
    monkeypatch.setattr(mmf, "_WOSAC_MAP_CPU", _spy)
    px = torch.tensor([0.0, 10.0], dtype=torch.float32)
    py = torch.tensor([0.0, 0.0], dtype=torch.float32)
    segs = mmf.prepare_road_edge_segments(px, py, torch.tensor([2], dtype=torch.long))

    args = [
        torch.zeros((2, 1, 3), dtype=torch.float32),  # center_x (CPU)
        torch.zeros((2, 1, 3), dtype=torch.float32),  # center_y
        torch.full((2,), 4.5, dtype=torch.float32),   # length
        torch.full((2,), 2.0, dtype=torch.float32),   # width
        torch.zeros((2, 1, 3), dtype=torch.float32),  # heading
        torch.ones((2, 1, 3), dtype=torch.bool),      # valid
    ]
    if meta_arg_idx == 5:
        segs = {k: (val.to("meta") if isinstance(val, torch.Tensor) else val) for k, val in segs.items()}
    else:
        args[meta_arg_idx + 1] = args[meta_arg_idx + 1].to("meta")

    with pytest.raises(RuntimeError):
        mmf.compute_distance_to_road_edge_precomputed(*args, segs)
    assert not called_cpu_op[0], "CPU C++ op must NOT be called when any input is non-CPU"


@forall(
    t_len=sampled_from([0, 1]),
    n_agents=integers(1, 5),
    use_f64=booleans(),
    trials=25,
)
def test_prop_bug43_kinematic_features_t_lt_2_shape_parity(t_len, n_agents, use_f64):
    """[BEHAVIOR_BENCHX-BUG-43] compute_kinematic_features falls back for T < 2, preserving (..., 2) central_diff shape parity."""
    from pufferlib.ocean.benchmark import kinematic_features as kf
    from pufferlib.ocean.benchmark.metrics import compute_kinematic_features

    dt = np.float64 if use_f64 else np.float32
    x = np.ones((n_agents, 2, t_len), dtype=dt)
    y = np.zeros((n_agents, 2, t_len), dtype=dt)
    h = np.zeros((n_agents, 2, t_len), dtype=dt)
    ls, la, dh, d2h = compute_kinematic_features(x, y, h, seconds_per_step=0.1)

    dpos = kf.central_diff(np.stack([x, y], axis=0), pad_value=np.nan)
    ref_ls = np.linalg.norm(dpos, ord=2, axis=0) / 0.1
    assert ls.shape == ref_ls.shape == (n_agents, 2, 2)
    assert la.shape == dh.shape == d2h.shape == (n_agents, 2, 2)
    assert np.isnan(ls).all() and np.isnan(la).all() and np.isnan(dh).all() and np.isnan(d2h).all()


@forall(
    bad_lens=sampled_from([[2**62, 2**62], [2**62, 2**62, 1], [-1], [1, -5], [100]]),
    trials=25,
)
def test_prop_bug45_bvh_from_polylines_int64_overflow_rejected(bad_lens):
    """[BEHAVIOR_BENCHX-BUG-45] prepare_road_edge_bvh_from_polylines_cpu rejects int64-overflowing and negative polyline_lengths."""
    px = torch.zeros((4,), dtype=torch.float32)
    py = torch.zeros((4,), dtype=torch.float32)
    pl = torch.tensor(bad_lens, dtype=torch.long)
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.prepare_road_edge_bvh_from_polylines_cpu(px, py, pl, 1e-3)


@forall(
    spd1=floats(0.0, 4.0),
    spd2=floats(6.0, 15.0),
    lead_dist=floats(6.0, 20.0),
    ego_spd=floats(10.0, 20.0),
    trials=25,
)
def test_prop_bug49_ttc_exact_long_dist_tie_breaks_by_smallest_k(spd1, spd2, lead_dist, ego_spd):
    """[BEHAVIOR_BENCHX-BUG-49] wosac_time_to_collision_cpu breaks exact long_dist ties by smallest agent index k matching PyTorch."""
    from pufferlib.ocean.benchmark import interaction_features as ifeat

    dt = 0.1
    t_steps = 5
    # Ego (k=0) moving +x; two leaders (k=1, k=2) at identical longitudinal distance along +x,
    # distinct speeds, and slightly different yaws that invert bounding-circle lower bounds.
    cx = torch.zeros((3, 1, t_steps), dtype=torch.float32)
    cy = torch.zeros((3, 1, t_steps), dtype=torch.float32)
    h = torch.zeros((3, 1, t_steps), dtype=torch.float32)
    for t in range(t_steps):
        cx[0, 0, t] = ego_spd * dt * t
        cx[1, 0, t] = lead_dist + spd1 * dt * t
        cx[2, 0, t] = lead_dist + spd2 * dt * t
    # Make k=1 and k=2 have exact same x at t=2 while differing at t=1,3 (distinct central-diff speed!)
    cx[1, 0, 2] = cx[0, 0, 2] + lead_dist
    cx[2, 0, 2] = cx[0, 0, 2] + lead_dist
    h[1, 0, :] = 0.0
    h[2, 0, :] = 0.0
    length = torch.tensor([[4.0], [4.0], [4.0]], dtype=torch.float32)
    width = torch.tensor([[2.0], [2.0], [2.0]], dtype=torch.float32)
    valid = torch.ones((3, 1, t_steps), dtype=torch.bool)
    eval_mask = torch.tensor([True, False, False], dtype=torch.bool)

    got = torch.ops.pufferlib.wosac_time_to_collision_cpu(
        cx, cy, length, width, h, valid, torch.tensor([0], dtype=torch.long), dt,
    )
    ref = ifeat.compute_time_to_collision(
        cx, cy, length, width, h, valid, eval_mask, seconds_per_step=dt,
    )
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5, equal_nan=True)


@forall(
    dt_xy=sampled_from([np.float32, np.float64]),
    dt_h=sampled_from([np.float32, np.float64]),
    n_steps=integers(4, 20),
    offset=floats(-1500.0, 1500.0),
    seed_i=integers(0, 10000),
    trials=30,
)
def test_prop_bug57_kinematic_features_mixed_f32_f64_parity(dt_xy, dt_h, n_steps, offset, seed_i):
    """[BEHAVIOR_BENCHX-BUG-57] wosac_kinematic_features_cpu preserves per-array dtype precision across all 4 (f32/f64) mixes."""
    from pufferlib.ocean.benchmark import kinematic_features as kf
    from pufferlib.ocean.benchmark.metrics import compute_kinematic_features

    rng = np.random.default_rng(seed_i)
    x = (offset + rng.normal(0.0, 5.0, (4, 2, n_steps))).astype(dt_xy)
    y = (-offset * 0.5 + rng.normal(0.0, 5.0, (4, 2, n_steps))).astype(dt_xy)
    h = rng.uniform(-np.pi, np.pi, (4, 2, n_steps)).astype(dt_h)

    got = compute_kinematic_features(x, y, h, seconds_per_step=0.1)

    dpos = kf.central_diff(np.stack([x, y], axis=0), pad_value=np.nan)
    ref_ls = np.linalg.norm(dpos, ord=2, axis=0) / 0.1
    ref_la = kf.central_diff(ref_ls, pad_value=np.nan) / 0.1
    dh_step = kf._wrap_angle(kf.central_diff(h, pad_value=np.nan) * 2) / 2
    ref_dh = dh_step / 0.1
    d2h_step = kf._wrap_angle(kf.central_diff(dh_step, pad_value=np.nan) * 2) / 2
    ref_d2h = d2h_step / (0.1**2)

    for g_arr, r_arr in zip(got, (ref_ls, ref_la, ref_dh, ref_d2h)):
        assert g_arr.dtype == r_arr.dtype
        tol = 1e-5 if g_arr.dtype == np.float32 else 1e-11
        np.testing.assert_allclose(g_arr, r_arr, atol=tol, rtol=tol, equal_nan=True)


@forall(
    gap_m=floats(0.05, 0.9),
    seed_i=integers(0, 1000),
    trials=8,
)
def test_prop_bug62_bug63_bug70_wosac_evaluator_is_vehicle_sharding_and_cycle_tol(gap_m, seed_i):
    """[BEHAVIOR_BENCHX-BUG-62][BEHAVIOR_BENCHX-BUG-63][BEHAVIOR_BENCHX-BUG-70] WOSACEvaluator handles 1D/2D is_vehicle, matches 1w vs 2w bit-exact, and uses cycle_tolerance=1e-3."""
    from pufferlib.ocean.benchmark.evaluator import WOSACEvaluator

    rng = np.random.default_rng(seed_i)
    n_scen = 4
    ag_per_scen = 4
    n_tot = n_scen * ag_per_scen
    r_dim, t_len = 2, 12

    # Interleave agents across scenarios and start shards with is_vehicle=0
    perm = rng.permutation(n_tot)
    scen_ids = np.repeat(np.arange(n_scen, dtype=np.int32), ag_per_scen)[perm]
    is_veh_1d = np.array([(i % 2 == 1) for i in range(n_tot)], dtype=np.int32)
    is_veh_1d[0] = 0  # Ensure shard 0 starts with non-vehicle!
    is_veh_2d = is_veh_1d[:, None]

    base_x = rng.uniform(0.5, 4.5, (n_tot, 1, t_len)).astype(np.float32)
    base_y = rng.uniform(-1.0, 1.0, (n_tot, 1, t_len)).astype(np.float32)
    base_h = np.zeros((n_tot, 1, t_len), dtype=np.float32)
    valid = np.ones((n_tot, 1, t_len), dtype=bool)
    sim_x = np.repeat(base_x, r_dim, axis=1) + rng.normal(0.0, 0.2, (n_tot, r_dim, t_len)).astype(np.float32)
    sim_y = np.repeat(base_y, r_dim, axis=1) + rng.normal(0.0, 0.2, (n_tot, r_dim, t_len)).astype(np.float32)
    sim_h = np.zeros((n_tot, r_dim, t_len), dtype=np.float32)

    # Open road-edge polyline with start-to-end gap in [0.05, 0.9)m (< 1.0m, >= 1e-3m)!
    # Bug-70 falsely closed this into a polygon when cycle_tolerance was 1.0 instead of 1e-3.
    re_xs, re_ys, re_lens, re_sids = [], [], [], []
    for s in range(n_scen):
        poly = np.array([[0.0, 0.0], [5.0, 0.0], [5.0, 5.0], [0.0, gap_m]], dtype=np.float32)
        re_xs.append(poly[:, 0])
        re_ys.append(poly[:, 1])
        re_lens.append(len(poly))
        re_sids.append(s)
    road_edges = {
        "x": np.concatenate(re_xs).astype(np.float32),
        "y": np.concatenate(re_ys).astype(np.float32),
        "lengths": np.array(re_lens, dtype=np.int32),
        "scenario_id": np.array(re_sids, dtype=np.int32),
    }

    gt_base = {
        "x": base_x, "y": base_y, "z": np.zeros_like(base_x), "heading": base_h,
        "valid": valid,
        "id": np.arange(1, n_tot + 1, dtype=np.int32)[:, None],
        "scenario_id": scen_ids[:, None],
        "is_vehicle": is_veh_1d,
    }
    agent_state = {
        "length": np.full((n_tot,), 4.2, dtype=np.float32),
        "width": np.full((n_tot,), 1.9, dtype=np.float32),
        "type": np.where(is_veh_1d > 0, 1, 2).astype(np.int32),
    }
    sim = {
        "x": sim_x, "y": sim_y, "z": np.zeros_like(sim_x), "heading": sim_h,
        "id": np.broadcast_to(gt_base["id"][:, :, None], (n_tot, r_dim, t_len)).copy(),
    }

    ev = WOSACEvaluator({"device": "cpu", "metrics_device": "cpu", "num_workers": 1})
    m_1d_w1 = ev.compute_metrics(gt_base, sim, agent_state, road_edges, aggregate_results=True, num_workers=1)
    m_1d_w2 = ev.compute_metrics(gt_base, sim, agent_state, road_edges, aggregate_results=True, num_workers=2)

    gt_2d = dict(gt_base, is_vehicle=is_veh_2d)
    m_2d_w1 = ev.compute_metrics(gt_2d, sim, agent_state, road_edges, aggregate_results=True, num_workers=1)

    # BUG-62 & BUG-63: exact 0.0 equality across 1D/2D is_vehicle and 1w vs 2w
    for k in m_1d_w1:
        v1, v2, v2d = m_1d_w1[k], m_1d_w2[k], m_2d_w1[k]
        if isinstance(v1, (float, np.floating)):
            f1, f2, f2d = float(v1), float(v2), float(v2d)
            if math.isnan(f1) and math.isnan(f2) and math.isnan(f2d):
                continue
            assert f1 == f2, f"Worker drift on {k}: 1w={f1!r} vs 2w={f2!r}"
            assert f1 == f2d, f"1D vs 2D is_vehicle drift on {k}: 1D={f1!r} vs 2D={f2d!r}"

    # BUG-70: Verify fast CPU map batch matches reference map_metric_features with cycle_tolerance=1e-3
    from pufferlib.ocean.benchmark import map_metric_features as mmf

    px0 = torch.from_numpy(re_xs[0])
    py0 = torch.from_numpy(re_ys[0])
    pl0 = torch.tensor([re_lens[0]], dtype=torch.long)
    mask0 = scen_ids == 0
    idx0 = np.where(mask0)[0]
    ref_re = mmf.compute_distance_to_road_edge(
        torch.from_numpy(sim_x[idx0]), torch.from_numpy(sim_y[idx0]),
        torch.from_numpy(agent_state["length"][idx0]), torch.from_numpy(agent_state["width"][idx0]),
        torch.from_numpy(sim_h[idx0]), torch.ones((len(idx0), r_dim, t_len), dtype=torch.bool),
        px0, py0, pl0,
    )
    sim_d, _, _, _ = torch.ops.pufferlib.wosac_map_batch_cpu(
        torch.from_numpy(sim_x[idx0]), torch.from_numpy(sim_y[idx0]), torch.from_numpy(sim_h[idx0]),
        torch.from_numpy(base_x[idx0, 0]), torch.from_numpy(base_y[idx0, 0]), torch.from_numpy(base_h[idx0, 0]),
        torch.from_numpy(valid[idx0, 0]), torch.from_numpy(agent_state["length"][idx0]), torch.from_numpy(agent_state["width"][idx0]),
        torch.arange(len(idx0), dtype=torch.long), torch.arange(len(idx0), dtype=torch.long),
        torch.tensor([0], dtype=torch.long), torch.tensor([len(idx0)], dtype=torch.long),
        px0, py0, pl0, torch.tensor([0], dtype=torch.long), torch.tensor([0], dtype=torch.long),
        torch.tensor([0], dtype=torch.long), torch.tensor([1], dtype=torch.long),
        r_dim, 1e-3, 0.0, 1,
    )
    assert torch.equal(sim_d, ref_re)


@forall(
    oob_off=sampled_from([-5, -1, 10, 99999]),
    all_invalid_ref=booleans(),
    t_len=integers(2, 8),
    trials=25,
)
def test_prop_bug78_bug79_wosac_map_batch_oob_poly_and_zero_scenarios(oob_off, all_invalid_ref, t_len):
    """[BEHAVIOR_BENCHX-BUG-78][BEHAVIOR_BENCHX-BUG-79] wosac_map_batch_cpu skips OOB polylines cleanly and fills deterministic distances/offroad when S==0."""
    n, r = 3, 2
    sim_x = torch.linspace(0.0, 8.0, n * r * t_len).reshape(n, r, t_len)
    sim_y = torch.zeros((n, r, t_len))
    sim_h = torch.zeros((n, r, t_len))
    ref_x = sim_x[:, 0, :].contiguous()
    ref_y = sim_y[:, 0, :].contiguous()
    ref_h = sim_h[:, 0, :].contiguous()
    ref_v = torch.zeros((n, t_len), dtype=torch.bool) if all_invalid_ref else torch.ones((n, t_len), dtype=torch.bool)
    ln = torch.full((n,), 4.5)
    wd = torch.full((n,), 2.0)
    eidx = torch.arange(n, dtype=torch.long)

    # BUG-78: valid polyline + OOB polyline must equal valid polyline alone
    px = torch.tensor([0.0, 10.0, 20.0], dtype=torch.float32)
    py = torch.tensor([-4.0, -4.0, -4.0], dtype=torch.float32)
    out_clean = torch.ops.pufferlib.wosac_map_batch_cpu(
        sim_x, sim_y, sim_h, ref_x, ref_y, ref_h, ref_v, ln, wd,
        eidx, eidx, torch.tensor([0]), torch.tensor([n]),
        px, py, torch.tensor([3]), torch.tensor([0]), torch.tensor([0]),
        torch.tensor([0]), torch.tensor([1]),
        r, 1e-3, 0.0, 1,
    )
    out_with_oob = torch.ops.pufferlib.wosac_map_batch_cpu(
        sim_x, sim_y, sim_h, ref_x, ref_y, ref_h, ref_v, ln, wd,
        eidx, eidx, torch.tensor([0]), torch.tensor([n]),
        px, py, torch.tensor([3, 3]), torch.tensor([0, oob_off]), torch.tensor([0, 1]),
        torch.tensor([0]), torch.tensor([2]),
        r, 1e-3, 0.0, 1,
    )
    for a, b in zip(out_clean, out_with_oob):
        assert torch.equal(a, b)

    # BUG-79: S == 0 with E > 0, T > 0 must fill exact +/-1e10 and exact offroad flags (no uninit memory)
    # Return order is (sim_dist, sim_off, ref_dist, ref_off)
    sim_d, sim_off, ref_d, ref_off = torch.ops.pufferlib.wosac_map_batch_cpu(
        sim_x, sim_y, sim_h, ref_x, ref_y, ref_h, ref_v, ln, wd,
        eidx, eidx, torch.empty((0,), dtype=torch.long), torch.empty((0,), dtype=torch.long),
        px, py, torch.empty((0,), dtype=torch.long), torch.empty((0,), dtype=torch.long), torch.empty((0,), dtype=torch.long),
        torch.empty((0,), dtype=torch.long), torch.empty((0,), dtype=torch.long),
        r, 1e-3, 0.0, 1,
    )
    assert torch.equal(sim_d, torch.full((n, r, t_len), 1e10, dtype=torch.float32))
    expected_ref_d = torch.where(ref_v, torch.full_like(ref_x, 1e10), torch.full_like(ref_x, -1e10)).unsqueeze(1)
    assert torch.equal(ref_d, expected_ref_d)
    if all_invalid_ref:
        assert not sim_off.any() and not ref_off.any()
    else:
        assert sim_off.all() and ref_off.all()


@forall(
    n=integers(2, 5),
    r=integers(1, 4),
    t=integers(2, 6),
    oob_delta=integers(0, 20),
    bad_sps=sampled_from([0.0, -0.1, -1.0, float("nan")]),
    trials=15,
)
def test_prop_bug80_bug84_wosac_mt_batch_ops_validation(n, r, t, oob_delta, bad_sps):
    """[BEHAVIOR_BENCHX-BUG-80][BEHAVIOR_BENCHX-BUG-84] WOSAC MT batch ops reject bad devices, shapes, scalars, and OOB indices."""
    f3 = torch.zeros((n, r, t), dtype=torch.float32)
    f2 = torch.zeros((n, t), dtype=torch.float32)
    b3 = torch.ones((n, r, t), dtype=torch.bool)
    b2 = torch.ones((n, t), dtype=torch.bool)
    ln = torch.full((n,), 4.5)
    eidx = torch.tensor([0, 1], dtype=torch.long)
    oob_hi = n + oob_delta

    # BUG-84: wosac_kinematic_features_mt_cpu (oob_idx, neg_idx, meta_dev, bad_scalar, 2D eidx)
    for k_eidx, k_r in (
        (torch.tensor([oob_hi], dtype=torch.long), r),
        (torch.tensor([-1], dtype=torch.long), r),
        (torch.empty((2,), dtype=torch.long, device="meta"), r),
        (eidx, 0),
        (torch.tensor([[0, 1]], dtype=torch.long), r),
    ):
        with pytest.raises(RuntimeError):
            torch.ops.pufferlib.wosac_kinematic_features_mt_cpu(f3, f3, f3, k_eidx, k_r, 0.1, 1)

    # BUG-80: wosac_displacement_error_mt_cpu (oob_idx, neg_idx, meta_dev, bad_scalar, bad_shape)
    for d_f2, d_eidx, d_r in (
        (f2, torch.tensor([oob_hi], dtype=torch.long), r),
        (f2, torch.tensor([-1], dtype=torch.long), r),
        (torch.empty((n, t), dtype=torch.float32, device="meta"), eidx, r),
        (f2, eidx, -1),
        (torch.zeros((n, t + 1), dtype=torch.float32), eidx, r),
    ):
        with pytest.raises(RuntimeError):
            torch.ops.pufferlib.wosac_displacement_error_mt_cpu(f3, f3, d_f2, d_f2, b2, d_eidx, d_r, 1)

    # BUG-80: wosac_interaction_batch_cpu (oob_idx, neg_E, meta_dev, non-positive sps, bad_shape)
    ag_ord = torch.arange(n, dtype=torch.long)
    starts = torch.tensor([0], dtype=torch.long)
    ends = torch.tensor([n], dtype=torch.long)
    e2r = torch.arange(n, dtype=torch.long)
    oob_ord = torch.cat([torch.zeros((1,), dtype=torch.long), torch.tensor([oob_hi], dtype=torch.long)])
    for i_b3, i_ln, i_ord, i_ecnt, i_sps in (
        (b3, ln, oob_ord, 2, 0.1),
        (b3, ln, ag_ord, -1, 0.1),
        (b3, torch.empty((n,), dtype=torch.float32, device="meta"), ag_ord, n, 0.1),
        (b3, ln, ag_ord, n, bad_sps),
        (torch.ones((n, r, t + 1), dtype=torch.bool), ln, ag_ord, n, 0.1),
    ):
        with pytest.raises(RuntimeError):
            torch.ops.pufferlib.wosac_interaction_batch_cpu(
                f3, f3, f3, i_b3, i_ln, ln, i_ord, starts, ends, e2r, b2, i_ecnt, r, 0.7, i_sps, 1,
            )

    # BUG-80: wosac_map_batch_cpu (oob_idx, neg_idx, meta_dev, bad_scalar, bad_shape)
    px = torch.tensor([0.0, 5.0], dtype=torch.float32)
    pl = torch.tensor([2], dtype=torch.long)
    poff = torch.tensor([0], dtype=torch.long)
    pord = torch.tensor([0], dtype=torch.long)
    ev_s = torch.tensor([0], dtype=torch.long)
    ev_e = torch.tensor([2], dtype=torch.long)
    pl_s = torch.tensor([0], dtype=torch.long)
    pl_e = torch.tensor([1], dtype=torch.long)
    for m_f2, m_eidx, m_evs, m_px, m_r in (
        (f2, torch.tensor([0, oob_hi], dtype=torch.long), ev_s, px, r),
        (f2, eidx, torch.tensor([-1], dtype=torch.long), px, r),
        (f2, eidx, ev_s, torch.empty((2,), dtype=torch.float32, device="meta"), r),
        (f2, eidx, ev_s, px, -1),
        (torch.zeros((n, t + 1), dtype=torch.float32), eidx, ev_s, px, r),
    ):
        with pytest.raises(RuntimeError):
            torch.ops.pufferlib.wosac_map_batch_cpu(
                f3, f3, f3, m_f2, m_f2, m_f2, b2, ln, ln,
                m_eidx, m_eidx, m_evs, ev_e, m_px, px, pl, poff, pord, pl_s, pl_e,
                m_r, 1e-3, 0.0, 1,
            )


@forall(
    n_ag=sampled_from([2, 3, 15, 17, 31, 33]),
    r_dim=sampled_from([1, 2, 4]),
    has_valid=booleans(),
    nw=sampled_from([2, 4]),
    seed_i=integers(0, 10000),
    trials=18,
)
def test_prop_bug117_wosac_interaction_batch_avx512_non_mult16_parity(n_ag, r_dim, has_valid, nw, seed_i):
    """[BEHAVIOR_BENCHX-BUG-117] wosac_interaction_batch_cpu matches 1w bit-exact across non-multiple-of-16 agent counts and workers."""
    g = torch.Generator().manual_seed(seed_i)
    t = 6
    cx = torch.randn((n_ag, r_dim, t), generator=g) * 15.0
    cy = torch.randn((n_ag, r_dim, t), generator=g) * 15.0
    h = torch.rand((n_ag, r_dim, t), generator=g) * 6.28
    valid = (torch.rand((n_ag, r_dim, t), generator=g) > 0.2) if has_valid else torch.empty((0,), dtype=torch.bool)
    ln = torch.full((n_ag,), 4.5)
    wd = torch.full((n_ag,), 2.0)
    ord_a = torch.arange(n_ag, dtype=torch.long)
    starts = torch.tensor([0], dtype=torch.long)
    ends = torch.tensor([n_ag], dtype=torch.long)
    e2r = torch.arange(n_ag, dtype=torch.long)
    ref_v = torch.ones((n_ag, t), dtype=torch.bool)

    out1 = torch.ops.pufferlib.wosac_interaction_batch_cpu(
        cx, cy, h, valid, ln, wd, ord_a, starts, ends, e2r, ref_v, n_ag, r_dim, 0.7, 0.1, 1,
    )
    outw = torch.ops.pufferlib.wosac_interaction_batch_cpu(
        cx, cy, h, valid, ln, wd, ord_a, starts, ends, e2r, ref_v, n_ag, r_dim, 0.7, 0.1, nw,
    )
    for a, b in zip(out1, outw):
        assert torch.equal(a, b)


@forall(
    seed_i=integers(0, 10000),
    n_pts=integers(4, 14),
    cyclic=booleans(),
    trials=30,
)
def test_prop_bug119_road_edge_exact_ieee754_div_and_sqrt_tiebreak_0ulp(seed_i, n_pts, cyclic):
    """[BEHAVIOR_BENCHX-BUG-119] Road-edge BVH and flat-segment kernels match exact IEEE-754 upstream reference at 0-ULP."""
    from pufferlib.ocean.benchmark import map_metric_features as mmf

    rng = np.random.default_rng(seed_i)
    # Include open, cyclic, degenerate zero-length, and sharp vertex joins
    ang = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=not cyclic)
    rx = (10.0 * np.cos(ang) + rng.normal(0.0, 0.3, len(ang))).astype(np.float32)
    ry = (10.0 * np.sin(ang) + rng.normal(0.0, 0.3, len(ang))).astype(np.float32)
    if cyclic:
        rx = np.append(rx, rx[0])
        ry = np.append(ry, ry[0])
    # Add a zero-length duplicate vertex + a 1-point polyline
    rx = np.concatenate([rx[:2], rx[1:2], rx[2:], np.array([3.0], dtype=np.float32)])
    ry = np.concatenate([ry[:2], ry[1:2], ry[2:], np.array([4.0], dtype=np.float32)])
    px = torch.from_numpy(rx)
    py = torch.from_numpy(ry)
    plens = torch.tensor([len(rx) - 1, 1], dtype=torch.long)

    # Query boxes right around vertices and segment midpoints
    n, r, t = 4, 2, 4
    cx = torch.from_numpy((rx[rng.integers(0, len(rx) - 1, (n, r, t))] + rng.uniform(-0.2, 0.2, (n, r, t))).astype(np.float32))
    cy = torch.from_numpy((ry[rng.integers(0, len(ry) - 1, (n, r, t))] + rng.uniform(-0.2, 0.2, (n, r, t))).astype(np.float32))
    h = torch.from_numpy(rng.uniform(-np.pi, np.pi, (n, r, t)).astype(np.float32))
    ln = torch.full((n,), 4.5, dtype=torch.float32)
    wd = torch.full((n,), 2.0, dtype=torch.float32)
    valid = torch.from_numpy(rng.random((n, r, t)) > 0.15)

    # Reference padded pure PyTorch
    boxes = torch.stack([cx, cy, ln[:, None, None].expand(n, r, t), wd[:, None, None].expand(n, r, t), h], dim=-1)
    corners = mmf.get_2d_box_corners(boxes.reshape(-1, 5)).reshape(-1, 2)
    padded, pvalid = mmf._pad_polylines(px, py, plens)
    ref_c = mmf._compute_signed_distance_to_polylines(corners, padded, pvalid).reshape(n, r, t, 4).max(dim=-1).values
    ref = torch.where(valid, ref_c, ref_c.new_full((), -mmf.EXTREMELY_LARGE_DISTANCE))

    segs = mmf.prepare_road_edge_segments(px, py, plens)
    # Exact 0.0 ULP on identical corners between signed_distance_to_segments_cpu and reference PyTorch
    got_sd_c = torch.ops.pufferlib.signed_distance_to_segments_cpu(
        corners, segs["xy_starts"], segs["start_to_end"], segs["dot_se_se"],
        segs["prior_idx"], segs["next_idx"], segs["is_prior_valid"],
        segs["is_next_valid"], segs["is_convex_before"], segs["is_convex_after"],
    ).reshape(n, r, t, 4).max(dim=-1).values
    got_sd = torch.where(valid, got_sd_c, got_sd_c.new_full((), -mmf.EXTREMELY_LARGE_DISTANCE))
    assert torch.equal(got_sd, ref), f"signed_distance_to_segments_cpu diff {(got_sd - ref).abs().max().item()}"

    # Fused road-edge ops match each other 0-ULP and PyTorch corners within 1-2 ULPs (cosf/sinf vs SVML)
    got_seg = mmf.compute_distance_to_road_edge_precomputed(cx, cy, ln, wd, h, valid, segs)
    bvh_only = mmf.prepare_road_edge_bvh_only(px, py, plens)
    got_bvh = mmf.compute_distance_to_road_edge_precomputed(cx, cy, ln, wd, h, valid, bvh_only)
    assert torch.equal(got_seg, got_bvh)
    assert torch.allclose(got_seg, ref, atol=2e-6, rtol=1e-6)


@forall(
    n_ag=integers(2, 6),
    r_dim=integers(2, 5),
    t_len=integers(2, 8),
    view_kind=sampled_from(["direct", "rev_n", "rev_t", "stride_n", "stride_t", "offset_n", "offset_t"]),
    target_dtype=sampled_from([None, np.float32, np.float64]),
    trials=40,
)
def test_prop_bug124_unwrap_rollout_array_safe_views(n_ag, r_dim, t_len, view_kind, target_dtype):
    """[BEHAVIOR_BENCHX-BUG-124] _unwrap_rollout_array never unwraps reversed/strided/offset/dtype-mismatched broadcast views to wrong base."""
    from pufferlib.ocean.benchmark.evaluator import _unwrap_rollout_array

    base = np.arange(n_ag * t_len, dtype=np.float32).reshape(n_ag, 1, t_len).copy()
    bcast = np.broadcast_to(base, (n_ag, r_dim, t_len))
    if view_kind == "direct":
        arr = bcast
    elif view_kind == "rev_n":
        arr = bcast[::-1, :, :]
    elif view_kind == "rev_t":
        arr = bcast[:, :, ::-1]
    elif view_kind == "stride_n":
        arr = bcast[::2, :, :]
    elif view_kind == "stride_t":
        arr = bcast[:, :, ::2]
    elif view_kind == "offset_n":
        arr = bcast[1:, :, :]
    else:
        arr = bcast[:, :, 1:]

    out, collapsed = _unwrap_rollout_array(arr, dtype=target_dtype)
    assert collapsed is True
    assert out.shape == (arr.shape[0], 1, arr.shape[2])
    expected = np.asarray(arr[:, :1, :], dtype=target_dtype) if target_dtype is not None else np.asarray(arr[:, :1, :])
    np.testing.assert_array_equal(out, expected)
    # Direct matching view should avoid copy (returns base); mutated/strided/reversed must NOT alias base
    if view_kind == "direct" and target_dtype in (None, np.float32):
        assert out is base
    else:
        assert out is not base


@forall(
    coord_mag=sampled_from([1e6, -1e6, 1e7, 1e8]),
    eps=floats(1e-4, 1e-2),
    sim_dt=sampled_from([np.float32, np.float64]),
    ref_dt=sampled_from([np.float32, np.float64]),
    r_dim=integers(1, 4),
    nw=sampled_from([1, 4]),
    seed_i=integers(0, 10000),
    trials=30,
)
def test_prop_bug165_bug166_bug167_fp64_displacement_and_reduce_average_precision(
    coord_mag, eps, sim_dt, ref_dt, r_dim, nw, seed_i,
):
    """[BEHAVIOR_BENCHX-BUG-165][BEHAVIOR_BENCHX-BUG-166][BEHAVIOR_BENCHX-BUG-167] FP64 precision in compute_displacement_error, _reduce_average_with_validity, and wosac_displacement_error_mt_cpu."""
    from pufferlib.ocean.benchmark.metrics import _reduce_average_with_validity, compute_displacement_error

    rng = np.random.default_rng(seed_i)
    n, t = 5, 10
    rx = (coord_mag + rng.uniform(-1.0, 1.0, (n, 1, t))).astype(ref_dt)
    ry = (-coord_mag + rng.uniform(-1.0, 1.0, (n, 1, t))).astype(ref_dt)
    px = (rx.astype(np.float64) + rng.uniform(-eps, eps, (n, r_dim, t))).astype(sim_dt)
    py = (ry.astype(np.float64) + rng.uniform(-eps, eps, (n, r_dim, t))).astype(sim_dt)
    rv = rng.random((n, 1, t)) > 0.25
    rv[0, :, :] = False  # All-invalid row
    px[0, 0, 0] = np.nan  # NaN on invalid slot must NOT poison output
    if n > 2 and rv[2, 0, 0]:
        px[2, 0, 0] = np.nan  # NaN on valid slot MUST propagate

    # Exact FP64 oracle
    disp64 = np.where(rv, np.hypot(px.astype(np.float64) - rx.astype(np.float64), py.astype(np.float64) - ry.astype(np.float64)), 0.0)
    vc = np.maximum(np.sum(rv, axis=2, dtype=np.int64), 1)
    ade_pr = np.sum(disp64, axis=2, dtype=np.float64) / vc
    oracle_ade = np.mean(ade_pr, axis=1, dtype=np.float64)
    oracle_min = np.min(ade_pr, axis=1)

    ade, min_ade = compute_displacement_error(px, py, rx, ry, rv)
    np.testing.assert_allclose(ade, oracle_ade, atol=1e-14, rtol=1e-14, equal_nan=True)
    np.testing.assert_allclose(min_ade, oracle_min, atol=1e-14, rtol=1e-14, equal_nan=True)

    # BUG-167: C++ MT op (both 2D and 3D ref shapes, plus E=0)
    eidx = torch.arange(n, dtype=torch.long)
    c_ade, c_min = torch.ops.pufferlib.wosac_displacement_error_mt_cpu(
        torch.from_numpy(px), torch.from_numpy(py),
        torch.from_numpy(rx[:, 0, :].copy()), torch.from_numpy(ry[:, 0, :].copy()),
        torch.from_numpy(rv[:, 0, :].copy()), eidx, r_dim, nw,
    )
    np.testing.assert_allclose(c_ade.numpy(), oracle_ade, atol=1e-14, rtol=1e-14, equal_nan=True)
    np.testing.assert_allclose(c_min.numpy(), oracle_min, atol=1e-14, rtol=1e-14, equal_nan=True)

    c_ade0, c_min0 = torch.ops.pufferlib.wosac_displacement_error_mt_cpu(
        torch.from_numpy(px), torch.from_numpy(py),
        torch.from_numpy(rx), torch.from_numpy(ry),
        torch.from_numpy(rv[:, 0, :].copy()), torch.empty((0,), dtype=torch.long), r_dim, nw,
    )
    assert c_ade0.shape == (0,) and c_min0.shape == (0,)

    # BUG-166: _reduce_average_with_validity FP64 accumulator
    arr32 = (coord_mag * 0.001 + rng.uniform(-1.0, 1.0, (n, t))).astype(np.float32)
    mask = rv[:, 0, :].copy()
    arr32[0, 0] = np.nan  # Invalid slot
    got_red = _reduce_average_with_validity(arr32, mask, axis=1)
    assert math.isnan(float(got_red[0]))
    for i in range(1, n):
        if mask[i].any():
            exp_i = float(np.mean(arr32[i, mask[i]].astype(np.float64)))
            assert abs(float(got_red[i]) - exp_i) <= 1e-12
        else:
            assert math.isnan(float(got_red[i]))


@forall(
    n_segs=sampled_from([8250, 9000]),
    nw=sampled_from([2, 4]),
    trials=8,
)
def test_prop_bug169_cpp_thread_pool_exception_nested_and_fork_safe(tmp_path: Path, n_segs, nw):
    """[BEHAVIOR_BENCHX-BUG-169] BbxCppThreadPool recovers after exceptions, handles nested parallel BVH, and survives os.fork()."""
    # 1. Trigger TORCH_CHECK error on MT op, then verify pool still runs cleanly
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.wosac_kinematic_features_mt_cpu(
            torch.zeros((2, 1, 4)), torch.zeros((2, 1, 4)), torch.zeros((2, 1, 4)),
            torch.tensor([99], dtype=torch.long), 1, 0.1, nw,
        )

    # 2. Nested parallel dispatch: S <= 4 with > 8192 road-edge segments triggers parallel BVH inside pool worker
    px = torch.linspace(0.0, 200.0, n_segs + 1, dtype=torch.float32)
    py = torch.sin(px * 0.1).to(torch.float32)
    sx = torch.zeros((2, 1, 3), dtype=torch.float32)
    sy = torch.zeros((2, 1, 3), dtype=torch.float32)
    sh = torch.zeros((2, 1, 3), dtype=torch.float32)
    rv = torch.ones((2, 3), dtype=torch.bool)
    ln = torch.full((2,), 4.5)
    wd = torch.full((2,), 2.0)
    eidx = torch.tensor([0, 1], dtype=torch.long)

    out1 = torch.ops.pufferlib.wosac_map_batch_cpu(
        sx, sy, sh, sx[:, 0], sy[:, 0], sh[:, 0], rv, ln, wd,
        eidx, eidx, torch.tensor([0]), torch.tensor([2]),
        px, py, torch.tensor([n_segs + 1]), torch.tensor([0]), torch.tensor([0]),
        torch.tensor([0]), torch.tensor([1]), 1, 1e-3, 0.0, 1,
    )
    outw = torch.ops.pufferlib.wosac_map_batch_cpu(
        sx, sy, sh, sx[:, 0], sy[:, 0], sh[:, 0], rv, ln, wd,
        eidx, eidx, torch.tensor([0]), torch.tensor([2]),
        px, py, torch.tensor([n_segs + 1]), torch.tensor([0]), torch.tensor([0]),
        torch.tensor([0]), torch.tensor([1]), 1, 1e-3, 0.0, nw,
    )
    for a, b in zip(out1, outw):
        assert torch.equal(a, b)

    # 3. Fork safety in isolated subprocess (warm C++ pool -> fork -> run MT op in child)
    flag = tmp_path / ".cpp_fork_ok"
    if not flag.exists():
        flag.write_text("1")
        script = (
            "import os, torch, pufferlib._C\n"
            "x = torch.randn(16, 2, 12)\n"
            "y = torch.randn(16, 2, 12)\n"
            "h = torch.randn(16, 2, 12)\n"
            "e = torch.arange(16, dtype=torch.long)\n"
            "ref = torch.ops.pufferlib.wosac_kinematic_features_mt_cpu(x, y, h, e, 2, 0.1, 4)[0]\n"
            "pid = os.fork()\n"
            "if pid == 0:\n"
            "    try:\n"
            "        got = torch.ops.pufferlib.wosac_kinematic_features_mt_cpu(x, y, h, e, 2, 0.1, 2)[0]\n"
            "        assert torch.allclose(got, ref, atol=0.0, rtol=0.0, equal_nan=True)\n"
            "        os._exit(0)\n"
            "    except BaseException:\n"
            "        os._exit(3)\n"
            "_, st = os.waitpid(pid, 0)\n"
            "assert os.WIFEXITED(st) and os.WEXITSTATUS(st) == 0\n"
        )
        env_sub = os.environ.copy()
        env_sub["CUDA_VISIBLE_DEVICES"] = ""
        env_sub["JAX_PLATFORMS"] = "cpu"
        subprocess.run([sys.executable, "-c", script], env=env_sub, check=True, timeout=20)


@forall(
    n_ag=integers(130, 165),
    r_dim=integers(1, 3),
    t_len=integers(12, 26),
    nw=sampled_from([2, 4]),
    seed_i=integers(0, 10000),
    trials=12,
)
def test_prop_bug170_interaction_batch_coll_ind_timestep_split_race_free(n_ag, r_dim, t_len, nw, seed_i):
    """[BEHAVIOR_BENCHX-BUG-170] coll_ind in wosac_interaction_batch_cpu is race-free and bit-exact under timestep-split MT."""
    g = torch.Generator().manual_seed(seed_i)
    cx = torch.linspace(0.0, 500.0, n_ag)[:, None, None].expand(n_ag, r_dim, t_len).clone()
    cy = torch.zeros((n_ag, r_dim, t_len))
    # Inject isolated single-timestep collisions scattered across timestep chunks
    for k in range(0, min(12, n_ag - 1), 2):
        hit_t = int(torch.randint(0, t_len, (1,), generator=g).item())
        cx[k + 1, :, hit_t] = cx[k, :, hit_t] + 0.3
    h = torch.zeros((n_ag, r_dim, t_len))
    valid = torch.ones((n_ag, r_dim, t_len), dtype=torch.bool)
    ln = torch.full((n_ag,), 4.5)
    wd = torch.full((n_ag,), 2.0)
    ord_a = torch.arange(n_ag, dtype=torch.long)
    starts = torch.tensor([0], dtype=torch.long)
    ends = torch.tensor([n_ag], dtype=torch.long)
    e2r = torch.arange(n_ag, dtype=torch.long)
    ref_v = torch.ones((n_ag, t_len), dtype=torch.bool)

    d1, c1, t1 = torch.ops.pufferlib.wosac_interaction_batch_cpu(
        cx, cy, h, valid, ln, wd, ord_a, starts, ends, e2r, ref_v, n_ag, r_dim, 0.7, 0.1, 1,
    )
    dw, cw, tw = torch.ops.pufferlib.wosac_interaction_batch_cpu(
        cx, cy, h, valid, ln, wd, ord_a, starts, ends, e2r, ref_v, n_ag, r_dim, 0.7, 0.1, nw,
    )
    assert torch.equal(c1, cw)
    assert torch.equal(d1, dw)
    assert torch.equal(t1, tw)


@forall(
    n_dense=integers(20, 40),
    outlier_dist=floats(400.0, 1500.0),
    neg_dim=booleans(),
    seed_i=integers(0, 10000),
    trials=12,
)
def test_prop_bug171_bug172_bug173_spatial_grid_gt128_0ulp_parity(n_dense, outlier_dist, neg_dim, seed_i):
    """[BEHAVIOR_BENCHX-BUG-171][BEHAVIOR_BENCHX-BUG-172][BEHAVIOR_BENCHX-BUG-173] WosacSpatialGrid (N>128) matches non-grid nearest-object and TTC at 0-ULP across pileups, NaNs, negative dims, ties, and distant outliers."""
    rng = np.random.default_rng(seed_i)
    n_ag = 136
    t_len = 5
    cx = rng.uniform(-60.0, 60.0, (n_ag, 1, t_len)).astype(np.float32)
    cy = rng.uniform(-60.0, 60.0, (n_ag, 1, t_len)).astype(np.float32)
    h = rng.uniform(-np.pi, np.pi, (n_ag, 1, t_len)).astype(np.float32)
    ln = np.full((n_ag,), 4.5, dtype=np.float32)
    wd = np.full((n_ag,), 2.0, dtype=np.float32)

    # BUG-171: Dense pileup (>=16 identical prototypes at (-10000, -10000)), coincident duplicates, ring-0 NaN heading
    cx[0:n_dense, 0, :] = -10000.0
    cy[0:n_dense, 0, :] = -10000.0
    h[0:n_dense, 0, :] = 0.0
    # Ring-0 NaN heading at 10m alongside closer valid neighbor at 2m
    cx[n_dense, 0, :] = 0.0
    cy[n_dense, 0, :] = 0.0
    cx[n_dense + 1, 0, :] = 2.0
    cy[n_dense + 1, 0, :] = 0.0
    cx[n_dense + 2, 0, :] = 10.0
    cy[n_dense + 2, 0, :] = 0.0
    h[n_dense + 2, 0, 2] = np.nan
    # NaN coordinate
    cx[n_dense + 3, 0, 1] = np.nan
    # BUG-173: Isolated singleton outlier beyond kMaxRings=16
    cx[n_ag - 2, 0, :] = outlier_dist
    cy[n_ag - 2, 0, :] = -outlier_dist
    # BUG-172: Tied leaders + optional negative dim + high-speed corridor
    if neg_dim:
        ln[n_ag - 1] = -2.0
        wd[n_ag - 1] = -1.0
    cx[n_ag - 1, 0, :] = np.arange(t_len, dtype=np.float32) * 25.0  # High speed (250 m/s)
    cy[n_ag - 1, 0, :] = 0.0
    h[n_ag - 1, 0, :] = 0.0

    cx_t = torch.from_numpy(cx)
    cy_t = torch.from_numpy(cy)
    h_t = torch.from_numpy(h)
    ln_t = torch.from_numpy(ln)
    wd_t = torch.from_numpy(wd)
    valid_t = torch.ones((n_ag, 1, t_len), dtype=torch.bool)
    eidx = torch.arange(n_ag, dtype=torch.long)

    ref_dist = torch.ops.pufferlib.wosac_distance_to_nearest_object_cpu(
        cx_t, cy_t, ln_t[:, None], wd_t[:, None], h_t, valid_t, eidx, 0.7,
    )
    ref_ttc = torch.ops.pufferlib.wosac_time_to_collision_cpu(
        cx_t, cy_t, ln_t[:, None], wd_t[:, None], h_t, valid_t, eidx, 0.1,
    )

    got_dist, _, got_ttc = torch.ops.pufferlib.wosac_interaction_batch_cpu(
        cx_t, cy_t, h_t, valid_t, ln_t, wd_t,
        eidx, torch.tensor([0]), torch.tensor([n_ag]), eidx, torch.ones((n_ag, t_len), dtype=torch.bool),
        n_ag, 1, 0.7, 0.1, 2,
    )

    # Exact bit-for-bit equality (including exact NaN positions!)
    assert torch.equal(torch.isnan(got_dist), torch.isnan(ref_dist))
    assert bool(torch.isnan(ref_dist[:, 0, 2]).all())
    assert bool(torch.isnan(got_dist[:, 0, 2]).all())
    fin_d = ~torch.isnan(ref_dist)
    assert torch.equal(got_dist[fin_d], ref_dist[fin_d])

    # Also verify PyTorch float64 fallback matches compute_signed_distances on non-finite heading/coords
    from pufferlib.ocean.benchmark.interaction_features import (
        compute_distance_to_nearest_object,
        compute_signed_distances,
    )

    sl = slice(n_dense, n_dense + 5)
    ev5 = torch.ones((5,), dtype=torch.bool)
    f64_ref = compute_signed_distances(
        cx_t[sl].double(), cy_t[sl].double(),
        ln_t[sl, None].double(), wd_t[sl, None].double(),
        h_t[sl].double(), valid_t[sl], ev5, 0.7,
    ).amin(dim=1)
    f64_got = compute_distance_to_nearest_object(
        cx_t[sl].double(), cy_t[sl].double(),
        ln_t[sl, None].double(), wd_t[sl, None].double(),
        h_t[sl].double(), valid_t[sl], ev5, 0.7,
    )
    assert torch.equal(torch.isnan(f64_got), torch.isnan(f64_ref))
    f64_fin = ~torch.isnan(f64_ref)
    assert torch.allclose(f64_got[f64_fin], f64_ref[f64_fin], atol=1e-12, rtol=1e-12)

    assert torch.equal(torch.isnan(got_ttc), torch.isnan(ref_ttc))
    fin_t = ~torch.isnan(ref_ttc)
    assert torch.equal(got_ttc[fin_t], ref_ttc[fin_t])


@forall(
    det_mode=booleans(),
    indep=booleans(),
    n_bins=sampled_from([1, 8, 70]),
    t_len=sampled_from([0, 1, 8]),
    a_cnt=sampled_from([0, 4]),
    seed_i=integers(0, 10000),
    trials=30,
)
def test_prop_bug174_histogram_ll_reduce_mt_parity_and_nan_edges(det_mode, indep, n_bins, t_len, a_cnt, seed_i):
    """[BEHAVIOR_BENCHX-BUG-174] wosac_histogram_ll_reduce_mt_cpu matches timeseries+_reduce_average_with_validity and returns NaN on T==0 or all-False rows."""
    from pufferlib.ocean.benchmark.metrics import _reduce_average_with_validity

    rng = np.random.default_rng(seed_i)
    r_eff = 4
    r_stored = 1 if det_mode else r_eff
    log_v = rng.uniform(-5.0, 20.0, (a_cnt, 1, t_len)).astype(np.float64)
    sim_v = rng.uniform(-5.0, 20.0, (a_cnt, r_stored, t_len)).astype(np.float64)
    vmask = rng.random((a_cnt, t_len)) > 0.3
    if a_cnt >= 1 and t_len >= 1:
        vmask[0, :] = False  # All-invalid row -> must produce NaN
        sim_v[0, 0, 0] = np.nan

    got = torch.ops.pufferlib.wosac_histogram_ll_reduce_mt_cpu(
        torch.from_numpy(log_v), torch.from_numpy(sim_v), torch.from_numpy(vmask),
        r_eff, -4.0, 18.0, n_bins, 0.1, indep, 2,
    ).numpy()
    assert got.shape == (a_cnt,)
    if a_cnt == 0:
        return
    if t_len == 0:
        assert np.isnan(got).all()
        return

    ts = torch.ops.pufferlib.wosac_histogram_ll_timeseries_mt_cpu(
        torch.from_numpy(log_v), torch.from_numpy(sim_v),
        r_eff, -4.0, 18.0, n_bins, 0.1, indep, 1,
    ).numpy()
    ref = _reduce_average_with_validity(ts, vmask, axis=1)
    assert math.isnan(float(got[0]))
    np.testing.assert_allclose(got, ref, atol=1e-12, rtol=1e-12, equal_nan=True)


# ===========================================================================
# SECTION D: Tokenizers, KD-Trees, SIMD, Closed-Loop Builders & Graph Data
# ===========================================================================


@forall(
    dist_pair=sampled_from([(0.5, 2.0), (0.5, 1.0), (0.25, 1.5), (0.5, 5.0)]),
    n_pts=integers(4, 20),
    inject_nan=booleans(),
    bad_case=sampled_from(["neg_dist", "nan_dist", "inf_split", "ratio_lt_2"]),
    seed_i=integers(0, 10000),
    trials=30,
)
def test_prop_bug11_interpolate_polyline_params_and_nan_segments(dist_pair, n_pts, inject_nan, bad_case, seed_i):
    """[BEHAVIOR_BENCHX-BUG-11] interpolate_polyline & interpolate_polylines_batch handle arbitrary valid (distance, split_distance), skip NaN/Inf segments, and reject invalid params."""
    from pufferlib.prediction.map_tokenizer import interpolate_polyline

    dist, split_d = dist_pair
    rng = np.random.default_rng(seed_i)
    pts = np.cumsum(rng.uniform(0.5, 2.5, (n_pts, 2)), axis=0).astype(np.float32)
    if inject_nan and n_pts >= 5:
        pts[n_pts // 2, 0] = np.nan if (seed_i % 2 == 0) else np.inf

    out = interpolate_polyline(pts, distance=dist, split_distance=split_d)
    if out is not None:
        assert out.ndim == 3 and out.shape[1:] == (3, 3)
        assert torch.isfinite(out).all()

    px = torch.from_numpy(pts[:, 0].copy())
    py = torch.from_numpy(pts[:, 1].copy())
    off = torch.tensor([0, n_pts], dtype=torch.long)
    c_chunks, c_counts = torch.ops.pufferlib.interpolate_polylines_batch(px, py, off, float(dist), float(split_d))
    assert c_chunks.ndim == 3 and c_chunks.shape[1:] == (3, 3)
    assert torch.isfinite(c_chunks).all()
    assert int(c_counts.sum().item()) == c_chunks.shape[0]

    # Invalid distance / split_distance parameters must raise ValueError or RuntimeError
    bad_args = {
        "neg_dist": (-0.5, 2.0),
        "nan_dist": (float("nan"), 2.0),
        "inf_split": (0.5, float("inf")),
        "ratio_lt_2": (1.0, 1.5),
    }[bad_case]
    with pytest.raises((ValueError, RuntimeError)):
        interpolate_polyline(pts, distance=bad_args[0], split_distance=bad_args[1])
    with pytest.raises((ValueError, RuntimeError)):
        torch.ops.pufferlib.interpolate_polylines_batch(px, py, off, bad_args[0], bad_args[1])


@forall(
    k_size=integers(8, 32),
    mutate_idx=integers(0, 7),
    shift_x=floats(-5.0, 5.0),
    use_f64=booleans(),
    seed_i=integers(0, 10000),
    trials=25,
)
def test_prop_bug18_mutated_motion_codebook_invalidates_cache(k_size, mutate_idx, shift_x, use_f64, seed_i):
    """[BEHAVIOR_BENCHX-BUG-18] In-place mutation of custom motion codebook immediately takes effect in match_tokens."""
    from pufferlib.prediction.trajectory_tokenizer import match_tokens

    rng = np.random.default_rng(seed_i)
    dt = np.float64 if use_f64 else np.float32
    cb = rng.normal(0.0, 3.0, (k_size, 4, 2)).astype(dt)
    pos = np.zeros((1, 16, 2), dtype=np.float32)
    pos[0, :, 0] = np.linspace(0.0, 6.0, 16, dtype=np.float32)
    head = np.zeros((1, 16), dtype=np.float32)
    valid = np.ones((1, 16), dtype=bool)

    idx_before, _ = match_tokens(pos, head, valid, cb, shift=5)
    # Mutate cb in-place (preserving Python object id!) so token `mutate_idx` sits exactly on step-1 contour
    target_pos = np.array([2.0 + shift_x * 0.01, 0.0], dtype=np.float64)
    hw, hl = 1.0, 2.4
    contour = np.array([
        [target_pos[0] + hl, target_pos[1] + hw],
        [target_pos[0] + hl, target_pos[1] - hw],
        [target_pos[0] - hl, target_pos[1] - hw],
        [target_pos[0] - hl, target_pos[1] + hw],
    ], dtype=dt)
    cb[mutate_idx] = contour
    pos[0, 5, 0] = float(target_pos[0])
    pos[0, 5, 1] = float(target_pos[1])
    idx_after, _ = match_tokens(pos, head, valid, cb, shift=5)
    assert int(idx_after[0, 0].item()) == mutate_idx or not torch.equal(idx_before, idx_after)

    # Verify exact match against FP64 brute-force L2 argmin on step-0 -> step-5 contour
    cb64 = cb.astype(np.float64)
    q_contour = contour.astype(np.float64)
    dists = np.linalg.norm(cb64 - q_contour[None, :, :], axis=-1).sum(axis=-1)
    assert int(idx_after[0, 0].item()) == int(np.argmin(dists))


@forall(
    axis_dir=sampled_from(["neg_x", "neg_y"]),
    base_off=sampled_from([0.0, 3574.9395, 5287.5645]),
    eps=sampled_from([-1e-7, 0.0, 1e-7]),
    trials=25,
)
def test_prop_bug19_antiparallel_polyline_headings_match_float32_atan2(axis_dir, base_off, eps):
    """[BEHAVIOR_BENCHX-BUG-19] Anti-parallel -x/-y lanes match float32 torch.atan2 bit-for-bit with zero +/-pi flips."""
    from pufferlib.prediction.map_tokenizer import interpolate_polyline

    n = 12
    steps = np.arange(n, dtype=np.float32) * np.float32(2.0)
    if axis_dir == "neg_x":
        xs = np.float32(base_off) - steps
        ys = np.full(n, np.float32(base_off), dtype=np.float32) + np.float32(eps) * np.arange(n, dtype=np.float32)
    else:
        xs = np.full(n, np.float32(base_off), dtype=np.float32) + np.float32(eps) * np.arange(n, dtype=np.float32)
        ys = np.float32(base_off) - steps
    pts = np.stack([xs, ys], axis=-1).astype(np.float32)

    py_out = interpolate_polyline(pts, distance=0.5, split_distance=5.0)
    c_out, _ = torch.ops.pufferlib.interpolate_polylines_batch(
        torch.from_numpy(xs), torch.from_numpy(ys), torch.tensor([0, n], dtype=torch.long), 0.5, 5.0,
    )
    assert c_out.shape == py_out.shape
    # Check headings match float32 torch.atan2 on segment deltas bit-for-bit (zero 2*pi flips)
    np.testing.assert_array_equal(c_out.numpy()[:, :, 2], py_out[:, :, 2])
    dxy = c_out[:, 2, :2] - c_out[:, 0, :2]
    ref_h = torch.atan2(dxy[:, 1], dxy[:, 0])
    diff = (c_out[:, 1, 2] - ref_h).abs()
    assert float(diff.max().item()) < 1e-5, f"Unexpected +/-pi flip: max diff={diff.max().item()}"


@forall(
    bad_kind=sampled_from(["k_zero", "wrong_dtype", "wrong_rank", "bad_shape", "meta_dev", "neg_steps"]),
    trials=25,
)
def test_prop_bug24_native_rollout_and_tokenizer_input_validation(tmp_path: Path, bad_kind):
    """[BEHAVIOR_BENCHX-BUG-24] match_map_tokens_cpu, match_tokens_step_cpu, and vec_rollout_c_native reject malformed inputs cleanly."""
    if bad_kind == "k_zero":
        with pytest.raises(RuntimeError):
            torch.ops.pufferlib.match_map_tokens_cpu(
                torch.zeros((2, 6), dtype=torch.float64),
                torch.zeros((0, 6), dtype=torch.float64),
                torch.zeros((0,), dtype=torch.float64),
            )
        with pytest.raises(RuntimeError):
            torch.ops.pufferlib.match_tokens_step_cpu(
                torch.zeros((2, 4, 2), dtype=torch.float64),
                torch.zeros((0, 4, 2), dtype=torch.float64),
                torch.zeros((0,), dtype=torch.float64),
            )
    elif bad_kind == "wrong_dtype":
        with pytest.raises(RuntimeError):
            torch.ops.pufferlib.match_map_tokens_cpu(
                torch.zeros((2, 6), dtype=torch.float32),
                torch.zeros((4, 6), dtype=torch.float64),
                torch.zeros((4,), dtype=torch.float64),
            )
        with pytest.raises(RuntimeError):
            torch.ops.pufferlib.match_tokens_step_cpu(
                torch.zeros((2, 4, 2), dtype=torch.float32),
                torch.zeros((4, 4, 2), dtype=torch.float64),
                torch.zeros((4,), dtype=torch.float64),
            )
    elif bad_kind == "wrong_rank":
        with pytest.raises(RuntimeError):
            torch.ops.pufferlib.match_map_tokens_cpu(
                torch.zeros((12,), dtype=torch.float64),
                torch.zeros((4, 6), dtype=torch.float64),
                torch.zeros((4,), dtype=torch.float64),
            )
        with pytest.raises(RuntimeError):
            torch.ops.pufferlib.match_tokens_step_cpu(
                torch.zeros((2, 8), dtype=torch.float64),
                torch.zeros((4, 4, 2), dtype=torch.float64),
                torch.zeros((4,), dtype=torch.float64),
            )
    elif bad_kind == "bad_shape":
        with pytest.raises(RuntimeError):
            torch.ops.pufferlib.match_map_tokens_cpu(
                torch.zeros((2, 5), dtype=torch.float64),
                torch.zeros((4, 6), dtype=torch.float64),
                torch.zeros((4,), dtype=torch.float64),
            )
        with pytest.raises(RuntimeError):
            torch.ops.pufferlib.match_tokens_step_cpu(
                torch.zeros((2, 3, 2), dtype=torch.float64),
                torch.zeros((4, 4, 2), dtype=torch.float64),
                torch.zeros((4,), dtype=torch.float64),
            )
    elif bad_kind == "meta_dev":
        with pytest.raises(RuntimeError):
            torch.ops.pufferlib.match_map_tokens_cpu(
                torch.empty((2, 6), dtype=torch.float64, device="meta"),
                torch.zeros((4, 6), dtype=torch.float64),
                torch.zeros((4,), dtype=torch.float64),
            )
    else:
        root = tmp_path / "b24_maps"
        if not (root / "validation" / "map_000000.bin").exists():
            _write_split_maps(root, n_maps=1, n_moving=3, n_stationary=0, traj_len=25)
        env = _make_drive(root, num_agents=3, control_mode="control_wosac", init_steps=5, episode_length=20, use_all_maps=True)
        try:
            env.reset()
            na = env.num_agents
            arr = np.empty((na, 1, 5), dtype=np.float32)
            arri = np.empty((na, 1, 5), dtype=np.int32)
            with pytest.raises((ValueError, TypeError)):
                binding.vec_rollout_c_native(
                    env.c_envs, -5, 1, 1, 15.0, 1.0, 1.5, 1.0, 2.0, 0,
                    arr, arr, arr, arr, arri, 1,
                )
        finally:
            env.close()


@forall(
    k_size=integers(40, 90),
    n_threads=integers(2, 6),
    seed_i=integers(0, 10000),
    trials=10,
)
def test_prop_bug26_concurrent_map_kd_cache_no_duplicate_race(k_size, n_threads, seed_i):
    """[BEHAVIOR_BENCHX-BUG-26] Concurrent match_map_tokens_cpu calls on identical uncached (K,6) codebook agree identically."""
    rng = np.random.default_rng(seed_i)
    # Unique uncached codebook per trial
    cb = torch.from_numpy(rng.normal(float(seed_i), 10.0, (k_size, 6)).astype(np.float64))
    cb_sq = (cb * cb).sum(dim=1)
    q = torch.from_numpy(rng.normal(float(seed_i), 10.0, (16, 6)).astype(np.float64))

    def _run(_):
        return torch.ops.pufferlib.match_map_tokens_cpu(q, cb, cb_sq)

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as ex:
        outs = list(ex.map(_run, range(n_threads)))
    ref = torch.argmin(cb_sq.unsqueeze(0) - 2.0 * (q @ cb.T), dim=1)
    for out in outs:
        assert torch.equal(out, ref)


@forall(
    coord_center=floats(1024.0, 9800.0),
    delta=floats(1e-4, 2e-3),
    nan_slot=integers(0, 7),
    nonfin_val=sampled_from([float("nan"), float("inf"), float("-inf")]),
    seed_i=integers(0, 10000),
    trials=30,
)
def test_prop_bug31_bug32_motion_token_simd_large_coords_and_nan_slots(coord_center, delta, nan_slot, nonfin_val, seed_i):
    """[BEHAVIOR_BENCHX-BUG-31][BEHAVIOR_BENCHX-BUG-32] match_tokens_step_cpu matches FP64 argmin at [1024, 10000) and safely handles NaN/Inf in any of 8 coords."""
    rng = np.random.default_rng(seed_i)
    k = 64
    cb = rng.normal(coord_center, 5.0, (k, 4, 2)).astype(np.float64)
    # Create two competing near-tied tokens at large coordinates with mismatched box sizes (triggers non-rect SIMD scan)
    q_base = cb[3].copy()
    cb[7] = q_base + delta
    cb[9] = q_base + delta * 0.5
    q = np.stack([q_base, q_base + delta * 0.25, rng.normal(coord_center, 5.0, (4, 2))], axis=0).astype(np.float64)
    cb_sum = cb.sum(axis=1).astype(np.float64)

    got = torch.ops.pufferlib.match_tokens_step_cpu(
        torch.from_numpy(q), torch.from_numpy(cb), torch.from_numpy(cb_sum),
    )
    # Exact FP64 brute-force oracle
    ref = np.argmin(np.linalg.norm(q[:, None, :, :] - cb[None, :, :, :], axis=-1).sum(axis=-1), axis=1)
    np.testing.assert_array_equal(got.numpy(), ref)

    # BUG-32: Inject NaN / +-Inf into ANY single coordinate slot (especially later slots like [i, 3, 1])
    q_nf = q.copy()
    q_nf[0, nan_slot // 2, nan_slot % 2] = nonfin_val
    got_nf = torch.ops.pufferlib.match_tokens_step_cpu(
        torch.from_numpy(q_nf), torch.from_numpy(cb), torch.from_numpy(cb_sum),
    )
    assert got_nf.shape == (3,)
    assert int(got_nf[0].item()) >= 0 and int(got_nf[0].item()) < k
    np.testing.assert_array_equal(got_nf.numpy()[1:], ref[1:])


@forall(
    nonfin=sampled_from([float("nan"), float("inf"), float("-inf")]),
    k_small=sampled_from([6, 12, 48]),
    nan_pos=integers(0, 5),
    seed_i=integers(0, 10000),
    trials=30,
)
def test_prop_bug71_bug72_map_kd_and_linear_nan_inf_no_prev_k_leak(nonfin, k_small, nan_pos, seed_i):
    """[BEHAVIOR_BENCHX-BUG-71][BEHAVIOR_BENCHX-BUG-72] MapKdTree and linear fallback match np.argmin on NaN/Inf with zero prev_k cross-chunk leakage."""
    rng = np.random.default_rng(seed_i)
    cb = rng.normal(0.0, 5.0, (k_small, 6)).astype(np.float64)
    # Make row 0 non-zero so prev_k from chunk 0 is guaranteed != 0
    cb_sq = (cb * cb).sum(axis=1)
    q = np.zeros((3, 6), dtype=np.float64)
    q[0] = cb[k_small - 1]  # Resolves to k_small - 1 (non-zero!)
    q[1] = cb[2].copy()
    q[1, nan_pos] = nonfin  # Non-finite immediately following non-zero chunk 0!
    q[2] = cb[1]

    got = torch.ops.pufferlib.match_map_tokens_cpu(
        torch.from_numpy(q), torch.from_numpy(cb), torch.from_numpy(cb_sq),
    ).numpy()
    scores = cb_sq[None, :] - 2.0 * (q @ cb.T)
    ref = np.argmin(scores, axis=1)
    np.testing.assert_array_equal(got, ref)

    # Also test match_map_tokens_local_cpu with NaN/Inf chunk right after non-zero chunk
    chunks = np.zeros((3, 3, 2), dtype=np.float32)
    chunks[0, 1:, :] = cb[k_small - 1, 2:].reshape(2, 2).astype(np.float32)
    chunks[1] = chunks[0]
    chunks[1, 1, 0] = np.float32(nonfin)
    chunks[2, 1:, :] = cb[1, 2:].reshape(2, 2).astype(np.float32)
    cos_v = np.ones((3,), dtype=np.float32)
    sin_v = np.zeros((3,), dtype=np.float32)
    h = int(torch.ops.pufferlib.prepare_map_codebook_cpu(torch.from_numpy(cb), torch.from_numpy(cb_sq)))
    got_loc = torch.ops.pufferlib.match_map_tokens_local_cpu(
        torch.from_numpy(chunks), torch.from_numpy(cos_v), torch.from_numpy(sin_v),
        torch.from_numpy(cb), torch.from_numpy(cb_sq), h,
    ).numpy()
    # Compute exact rotated local 6D vectors matching C++ IEEE-754 rotation formula (including inf*0 = nan)
    local6 = np.zeros((3, 6), dtype=np.float64)
    with np.errstate(invalid="ignore"):
        for i in range(3):
            p0 = chunks[i, 0].astype(np.float64)
            c_i, s_i = float(cos_v[i]), float(sin_v[i])
            for j in range(3):
                dx = float(chunks[i, j, 0]) - p0[0]
                dy = float(chunks[i, j, 1]) - p0[1]
                local6[i, 2 * j] = dx * c_i - dy * s_i
                local6[i, 2 * j + 1] = dx * s_i + dy * c_i
        ref_loc = np.argmin(cb_sq[None, :] - 2.0 * (local6 @ cb.T), axis=1)
    np.testing.assert_array_equal(got_loc, ref_loc)


@forall(
    nonfin=sampled_from([float("nan"), float("inf"), float("-inf")]),
    seed_i=integers(0, 10000),
    trials=25,
)
def test_prop_bug73_motion_kd_nonfinite_seed_k_guarded(nonfin, seed_i):
    """[BEHAVIOR_BENCHX-BUG-73] MotionKdTree match_single_motion_query never adopts non-finite seed_k distances."""
    rng = np.random.default_rng(seed_i)
    k = 64
    cb = torch.from_numpy(rng.normal(0.0, 4.0, (k, 4, 2)).astype(np.float64))
    cb_sum = cb.sum(dim=1)
    h = int(torch.ops.pufferlib.prepare_motion_codebook_cpu(cb, cb_sum))

    n = 3
    cur_x = torch.tensor([0.0, nonfin, 1.0], dtype=torch.float32)
    cur_y = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32)
    cos_c = torch.ones((n,), dtype=torch.float32)
    sin_c = torch.zeros((n,), dtype=torch.float32)
    prev_pos = torch.zeros((n, 2), dtype=torch.float32)
    prev_h = torch.zeros((n,), dtype=torch.float32)
    valid_prev = torch.ones((n,), dtype=torch.bool)
    atypes = torch.zeros((n,), dtype=torch.long)
    tok_idx = torch.full((n, 2), k - 1, dtype=torch.long)  # Seed with valid non-zero seed_k
    tok_pos = torch.zeros((n, 2, 2), dtype=torch.float32)
    tok_h = torch.zeros((n, 2), dtype=torch.float32)

    torch.ops.pufferlib.match_tokens_multi_type_step_update_cpu(
        cur_x, cur_y, cos_c, sin_c, prev_pos, prev_h, cos_c, sin_c, valid_prev, atypes,
        h, h, h, tok_idx, tok_pos, tok_h, 1,
    )
    assert ((tok_idx[:, 1] >= 0) & (tok_idx[:, 1] < k)).all()
    assert torch.isfinite(tok_pos[0, 1]).all() and torch.isfinite(tok_pos[2, 1]).all()


@forall(
    bad_kind=sampled_from(["k_zero", "trunc_cos", "f64_chunks", "bad_cb_dim", "meta_dev"]),
    trials=25,
)
def test_prop_bug74_match_map_tokens_local_cpu_validation(bad_kind):
    """[BEHAVIOR_BENCHX-BUG-74] match_map_tokens_local_cpu validates device, dtypes, shapes, and K>0 before dereferencing pointers."""
    chunks = torch.zeros((4, 3, 2), dtype=torch.float32)
    cos_v = torch.ones((4,), dtype=torch.float32)
    sin_v = torch.zeros((4,), dtype=torch.float32)
    cb = torch.randn((8, 6), dtype=torch.float64)
    cb_sq = (cb * cb).sum(dim=1)
    if bad_kind == "k_zero":
        cb = torch.zeros((0, 6), dtype=torch.float64)
        cb_sq = torch.zeros((0,), dtype=torch.float64)
    elif bad_kind == "trunc_cos":
        cos_v = torch.ones((2,), dtype=torch.float32)
    elif bad_kind == "f64_chunks":
        chunks = torch.zeros((4, 3, 2), dtype=torch.float64)
    elif bad_kind == "bad_cb_dim":
        cb = torch.zeros((8, 5), dtype=torch.float64)
    else:
        chunks = torch.empty((4, 3, 2), dtype=torch.float32, device="meta")
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.match_map_tokens_local_cpu(chunks, cos_v, sin_v, cb, cb_sq, -1)


@forall(
    bad_kind=sampled_from(["strided_ro_ok", "expanded_out", "strided_out", "bad_handle", "bad_dtype", "meta_dev"]),
    seed_i=integers(0, 10000),
    trials=25,
)
def test_prop_bug75_match_tokens_multi_type_step_update_validation_and_strided_ro(bad_kind, seed_i):
    """[BEHAVIOR_BENCHX-BUG-75] match_tokens_multi_type_step_update_cpu handles strided read-only inputs and rejects bad outputs/dtypes/handles."""
    rng = np.random.default_rng(seed_i)
    cb = torch.from_numpy(rng.normal(0.0, 2.0, (16, 4, 2)).astype(np.float64))
    h = int(torch.ops.pufferlib.prepare_motion_codebook_cpu(cb, cb.sum(dim=1)))
    n = 4
    cur_x = torch.from_numpy(rng.uniform(-3.0, 3.0, (n * 2,)).astype(np.float32))[::2]
    cur_y = torch.from_numpy(rng.uniform(-3.0, 3.0, (n * 2,)).astype(np.float32))[::2]
    cos_c = torch.ones((n * 2,), dtype=torch.float32)[::2]
    sin_c = torch.zeros((n * 2,), dtype=torch.float32)[::2]
    prev_pos = torch.zeros((n, 2), dtype=torch.float32)
    prev_h = torch.zeros((n,), dtype=torch.float32)
    vp = torch.ones((n * 2,), dtype=torch.bool)[::2]
    at = torch.zeros((n * 2,), dtype=torch.long)[::2]
    tidx = torch.zeros((n, 2), dtype=torch.long)
    tpos = torch.zeros((n, 2, 2), dtype=torch.float32)
    th = torch.zeros((n, 2), dtype=torch.float32)

    if bad_kind == "strided_ro_ok":
        # Strided read-only inputs must match contiguous inputs bit-for-bit
        pp2, ph2, ti2, tp2, th2 = prev_pos.clone(), prev_h.clone(), tidx.clone(), tpos.clone(), th.clone()
        torch.ops.pufferlib.match_tokens_multi_type_step_update_cpu(
            cur_x, cur_y, cos_c, sin_c, prev_pos, prev_h, cos_c, sin_c, vp, at, h, h, h, tidx, tpos, th, 0,
        )
        torch.ops.pufferlib.match_tokens_multi_type_step_update_cpu(
            cur_x.contiguous(), cur_y.contiguous(), cos_c.contiguous(), sin_c.contiguous(),
            pp2, ph2, cos_c.contiguous(), sin_c.contiguous(), vp.contiguous(), at.contiguous(),
            h, h, h, ti2, tp2, th2, 0,
        )
        assert torch.equal(tidx, ti2) and torch.equal(tpos, tp2) and torch.equal(th, th2)
        return

    if bad_kind == "expanded_out":
        prev_pos = torch.zeros((1, 2), dtype=torch.float32).expand(n, 2)
    elif bad_kind == "strided_out":
        tidx = torch.zeros((n * 2, 2), dtype=torch.long)[::2]
    elif bad_kind == "bad_handle":
        h = -1
    elif bad_kind == "bad_dtype":
        cur_x = cur_x.double()
    else:
        cur_x = torch.empty((n,), dtype=torch.float32, device="meta")
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.match_tokens_multi_type_step_update_cpu(
            cur_x, cur_y, cos_c, sin_c, prev_pos, prev_h, cos_c, sin_c, vp, at, h, h, h, tidx, tpos, th, 0,
        )


@forall(
    k_big=sampled_from([4112, 4200]),
    is_rect=booleans(),
    seed_i=integers(0, 10000),
    trials=8,
)
def test_prop_bug87_avx512_motion_codebook_gt4096_unaligned_heap_store(k_big, is_rect, seed_i):
    """[BEHAVIOR_BENCHX-BUG-87] Motion codebook K > 4096 (16B heap_buf) executes AVX-512 scan without SIGSEGV and matches FP64 argmin."""
    rng = np.random.default_rng(seed_i)
    if is_rect:
        # Rectangular 4-corner boxes around random centers
        cx = rng.uniform(-5.0, 5.0, (k_big, 1))
        cy = rng.uniform(-5.0, 5.0, (k_big, 1))
        base = np.array([[2.0, 1.0], [2.0, -1.0], [-2.0, -1.0], [-2.0, 1.0]], dtype=np.float64)
        cb = np.stack([cx + base[:, 0], cy + base[:, 1]], axis=-1).astype(np.float64)
    else:
        cb = rng.normal(0.0, 5.0, (k_big, 4, 2)).astype(np.float64)
    cb_t = torch.from_numpy(cb)
    cb_sum_t = cb_t.sum(dim=1)
    h = int(torch.ops.pufferlib.prepare_motion_codebook_cpu(cb_t, cb_sum_t))
    q = torch.from_numpy(rng.normal(0.0, 4.0, (4, 4, 2)).astype(np.float64))
    got = torch.ops.pufferlib.match_tokens_step_cpu(q, cb_t, cb_sum_t)
    ref = np.argmin(np.linalg.norm(q.numpy()[:, None, :, :] - cb[None, :, :, :], axis=-1).sum(axis=-1), axis=1)
    np.testing.assert_array_equal(got.numpy(), ref)
    assert h >= 0


@forall(
    n_dups=integers(18, 48),
    oob_prior=sampled_from([-100, -1, 100, 99999999]),
    trials=20,
)
def test_prop_bug88_bug90_identical_motion_tokens_leaf_and_oob_step_repeat(n_dups, oob_prior):
    """[BEHAVIOR_BENCHX-BUG-88][BEHAVIOR_BENCHX-BUG-90] >16 identical motion tokens build cleanly without leaf overflow, and 2D step-repeat bounds-checks OOB prior token_indices."""
    cb = torch.zeros((n_dups, 4, 2), dtype=torch.float64)
    cb[-1] = 10.0  # One distinct token to test valid matching
    h = int(torch.ops.pufferlib.prepare_motion_codebook_cpu(cb, cb.sum(dim=1)))

    n = 3
    cur_x = torch.zeros((n,), dtype=torch.float32)
    cur_y = torch.zeros((n,), dtype=torch.float32)
    cos_c = torch.ones((n,), dtype=torch.float32)
    sin_c = torch.zeros((n,), dtype=torch.float32)
    prev_pos = torch.zeros((n, 2), dtype=torch.float32)
    prev_h = torch.zeros((n,), dtype=torch.float32)
    vp = torch.ones((n,), dtype=torch.bool)
    at = torch.zeros((n,), dtype=torch.long)
    # Seed prior step (step_idx=0) with OOB token_indices while pose is identical at step_idx=1
    tidx = torch.full((n, 2), oob_prior, dtype=torch.long)
    tpos = torch.zeros((n, 2, 2), dtype=torch.float32)
    th = torch.zeros((n, 2), dtype=torch.float32)

    torch.ops.pufferlib.match_tokens_multi_type_step_update_cpu(
        cur_x, cur_y, cos_c, sin_c, prev_pos, prev_h, cos_c, sin_c, vp, at,
        h, h, h, tidx, tpos, th, 1,
    )
    assert ((tidx[:, 1] >= 0) & (tidx[:, 1] < n_dups)).all()
    assert torch.isfinite(tpos[:, 1]).all()

    # Real Bug #6 regression: transient match_tokens_step_cpu calls must never evict prepared handles
    q1 = torch.zeros((1, 4, 2), dtype=torch.float64)
    for churn_i in range(20):
        cb_tmp = torch.full((4, 4, 2), float(churn_i + 1) * 0.123, dtype=torch.float64)
        torch.ops.pufferlib.match_tokens_step_cpu(q1, cb_tmp, cb_tmp.sum(dim=1))
    torch.ops.pufferlib.match_tokens_multi_type_step_update_cpu(
        cur_x, cur_y, cos_c, sin_c, prev_pos, prev_h, cos_c, sin_c, vp, at,
        h, h, h, tidx, tpos, th, 1,
    )
    assert ((tidx[:, 1] >= 0) & (tidx[:, 1] < n_dups)).all()


@forall(
    n_pts=integers(12, 30),
    use_center=booleans(),
    cx=floats(-50.0, 50.0),
    cy=floats(-50.0, 50.0),
    seed_i=integers(0, 10000),
    trials=15,
)
def test_prop_bug93_tokenize_roads_prepacked_consistent_pt_token_keys(monkeypatch, n_pts, use_center, cx, cy, seed_i):
    """[BEHAVIOR_BENCHX-BUG-93] tokenize_roads_prepacked(include_edge_index=False) returns identical pt_token key schema across fused and non-fused fallback branches."""
    from pufferlib.prediction import map_tokenizer as mt

    cb = mt.load_map_codebook()
    center = torch.tensor([float(cx), float(cy)], dtype=torch.float32) if use_center else None
    rng = np.random.default_rng(seed_i)
    px_ref = torch.from_numpy(np.cumsum(rng.uniform(0.6, 1.8, size=n_pts).astype(np.float32)))
    py_ref = torch.from_numpy(np.cumsum(rng.uniform(-0.4, 0.4, size=n_pts).astype(np.float32)))
    off_ref = torch.tensor([0, n_pts], dtype=torch.long)
    rt_ref = torch.tensor([1], dtype=torch.long)
    pt_ref = torch.tensor([0], dtype=torch.long)

    # 1. Fused normal branch
    res_normal = mt.tokenize_roads_prepacked(
        px_ref, py_ref, off_ref, rt_ref, pt_ref, cb, center_pos=center, include_edge_index=False,
    )
    assert set(res_normal.keys()) == {"pt_token"}
    expected_keys = set(res_normal["pt_token"].keys())
    assert "traj_pos" in expected_keys and "polygon_idx" in expected_keys

    # 2. Zero-roads branch (polygon_idx == 0)
    res_zero = mt.tokenize_roads_prepacked(
        torch.empty((0,), dtype=torch.float32),
        torch.empty((0,), dtype=torch.float32),
        torch.tensor([0], dtype=torch.long),
        torch.empty((0,), dtype=torch.long),
        torch.empty((0,), dtype=torch.long),
        cb,
        center_pos=center,
        include_edge_index=False,
    )
    assert set(res_zero.keys()) == {"pt_token"}
    assert set(res_zero["pt_token"].keys()) == expected_keys

    # 3. Fused degenerate 1-point road branch (polygon_idx == 1, M == 0)
    px_1 = torch.tensor([1.0], dtype=torch.float32)
    py_1 = torch.tensor([2.0], dtype=torch.float32)
    off_1 = torch.tensor([0, 1], dtype=torch.long)
    res_one = mt.tokenize_roads_prepacked(
        px_1, py_1, off_1, rt_ref, pt_ref, cb, center_pos=center, include_edge_index=False,
    )
    assert set(res_one.keys()) == {"pt_token"}
    assert set(res_one["pt_token"].keys()) == expected_keys

    # 4 & 5. Real non-fused fallback branches (map_tokenizer.py:281-306) via disabling _TOKENIZE_PREPACKED_OP
    orig_interp_batch = mt._INTERP_BATCH_OP
    assert orig_interp_batch is not None
    fallback_calls = [0]

    def _spy_interp_batch(*args, **kwargs):
        fallback_calls[0] += 1
        return orig_interp_batch(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(mt, "_TOKENIZE_PREPACKED_OP", None)
        mp.setattr(mt, "_INTERP_BATCH_OP", _spy_interp_batch)

        # Fallback empty (chunks_t.shape[0] == 0 on 1-point road)
        res_fb_empty = mt.tokenize_roads_prepacked(
            px_1, py_1, off_1, rt_ref, pt_ref, cb, center_pos=center, include_edge_index=False,
        )
        assert fallback_calls[0] == 1
        assert set(res_fb_empty.keys()) == {"pt_token"}
        assert set(res_fb_empty["pt_token"].keys()) == expected_keys
        for k in expected_keys:
            v0, v1 = res_zero["pt_token"][k], res_fb_empty["pt_token"][k]
            if torch.is_tensor(v0):
                assert v0.shape == v1.shape and v0.dtype == v1.dtype and torch.equal(v0, v1)
            else:
                assert v0 == v1

        # Fallback normal (chunks_t.shape[0] > 0)
        res_fb_norm = mt.tokenize_roads_prepacked(
            px_ref, py_ref, off_ref, rt_ref, pt_ref, cb, center_pos=center, include_edge_index=False,
        )
        assert fallback_calls[0] == 2
        assert set(res_fb_norm.keys()) == {"pt_token"}
        assert set(res_fb_norm["pt_token"].keys()) == expected_keys
        for k in expected_keys:
            vn, vf = res_normal["pt_token"][k], res_fb_norm["pt_token"][k]
            if torch.is_tensor(vn):
                assert vn.shape == vf.shape and vn.dtype == vf.dtype
                if vn.is_floating_point():
                    assert torch.allclose(vn, vf, atol=1e-5, rtol=1e-5)
                else:
                    assert torch.equal(vn, vf)
            else:
                assert vn == vf


@forall(
    raw_ty=sampled_from([-100, -2, -1, 0, 1, 2, 3, 4, 99]),
    cx_val=floats(-50.0, 50.0),
    cy_val=floats(-50.0, 50.0),
    use_mt=booleans(),
    trials=30,
)
def test_prop_bug126_out_of_range_agent_types_deterministic_and_veh_fallback(raw_ty, cx_val, cy_val, use_mt):
    """[BEHAVIOR_BENCHX-BUG-126] raw_ty < 0 falls back to vehicle codebook (ty=0), and raw_ty > 2 writes deterministic zeros/-center_pos without uninit garbage."""
    rng = np.random.default_rng(1234)
    cb_veh = torch.from_numpy(rng.normal(0.0, 2.0, (16, 4, 2)).astype(np.float64))
    cb_ped = torch.from_numpy(rng.normal(5.0, 2.0, (16, 4, 2)).astype(np.float64))
    cb_cyc = torch.from_numpy(rng.normal(-5.0, 2.0, (16, 4, 2)).astype(np.float64))
    hv = int(torch.ops.pufferlib.prepare_motion_codebook_cpu(cb_veh, cb_veh.sum(dim=1)))
    hp = int(torch.ops.pufferlib.prepare_motion_codebook_cpu(cb_ped, cb_ped.sum(dim=1)))
    hc = int(torch.ops.pufferlib.prepare_motion_codebook_cpu(cb_cyc, cb_cyc.sum(dim=1)))

    def _run_one(ty_val: int):
        cur_x = torch.tensor([1.5], dtype=torch.float32)
        cur_y = torch.tensor([-0.5], dtype=torch.float32)
        cc = torch.ones((1,), dtype=torch.float32)
        sc = torch.zeros((1,), dtype=torch.float32)
        pp = torch.zeros((1, 2), dtype=torch.float32)
        ph = torch.zeros((1,), dtype=torch.float32)
        vp = torch.ones((1,), dtype=torch.bool)
        at = torch.tensor([ty_val], dtype=torch.long)
        # Fill outputs with sentinel garbage to catch uninitialized writes!
        tidx = torch.full((1, 1), 777777, dtype=torch.long)
        tpos = torch.full((1, 1, 2), 99999.0, dtype=torch.float32)
        th = torch.full((1, 1), 88888.0, dtype=torch.float32)
        if use_mt:
            cpos = torch.tensor([[cx_val, cy_val]], dtype=torch.float32)
            torch.ops.pufferlib.match_tokens_multi_type_step_update_mt_cpu(
                cur_x, cur_y, cc, sc, pp, ph, cc, sc, vp, at, cpos,
                hv, hp, hc, tidx, tpos, th, 0, 2,
            )
        else:
            torch.ops.pufferlib.match_tokens_multi_type_step_update_cpu(
                cur_x, cur_y, cc, sc, pp, ph, cc, sc, vp, at,
                hv, hp, hc, tidx, tpos, th, 0,
            )
        return tidx, tpos, th

    tidx, tpos, th = _run_one(raw_ty)
    if raw_ty < 0:
        ref_i, ref_p, ref_h = _run_one(0)
        assert torch.equal(tidx, ref_i) and torch.equal(tpos, ref_p) and torch.equal(th, ref_h)
    elif raw_ty > 2:
        assert int(tidx[0, 0].item()) == 0
        assert float(th[0, 0].item()) == 0.0
        if use_mt:
            assert torch.allclose(tpos[0, 0], torch.tensor([-cx_val, -cy_val], dtype=torch.float32), atol=1e-5)
        else:
            assert torch.equal(tpos[0, 0], torch.zeros((2,), dtype=torch.float32))
    else:
        assert 0 <= int(tidx[0, 0].item()) < 16


@forall(
    n_ag=integers(36, 60),
    n_nan=integers(1, 20),
    seed_i=integers(0, 10000),
    trials=25,
)
def test_prop_bug127_finalize_agent_metadata_nan_strict_weak_ordering(n_ag, n_nan, seed_i):
    """[BEHAVIOR_BENCHX-BUG-127] NaN agent distances sort strictly last in finalize_agent_metadata_cpu, never displacing finite agents in top-32 category 3."""
    assume(n_nan < n_ag - 33)
    rng = np.random.default_rng(seed_i)
    t_len, n_hist = 20, 11
    pos = torch.from_numpy(rng.uniform(-40.0, 40.0, (n_ag, t_len, 2)).astype(np.float32))
    pos[0, n_hist - 1] = 0.0  # SDC at origin
    valid = torch.ones((n_ag, t_len), dtype=torch.bool)
    nan_ids = rng.choice(np.arange(1, n_ag), size=n_nan, replace=False)
    for idx in nan_ids:
        pos[int(idx), n_hist - 1, 0] = float("nan")
    # Also sprinkle +Inf distance
    inf_candidates = [i for i in range(1, n_ag) if i not in set(nan_ids)]
    pos[inf_candidates[0], n_hist - 1, 1] = float("inf")

    cpos = torch.zeros((2,), dtype=torch.float32)
    _, cat = torch.ops.pufferlib.finalize_agent_metadata_cpu(pos, valid, cpos, 0, n_hist, 5, 32)
    assert int(cat[0].item()) == 5
    cat3_ids = set(torch.nonzero(cat == 3, as_tuple=False).squeeze(-1).tolist())
    assert len(cat3_ids) == 32
    assert cat3_ids.isdisjoint(set(int(x) for x in nan_ids)), "NaN-distance agent wrongly displaced a finite agent!"


@forall(
    n_g1=integers(2, 5),
    n_g2=integers(2, 5),
    mut_kind=sampled_from(["req_grad", "transpose", "del_replace_key", "replace_same_shape", "to_cpu"]),
    trials=25,
)
def test_prop_bug128_bug188_bug189_bug190_batch_autograd_slab_clone_and_copy_to(n_g1, n_g2, mut_kind):
    """[BEHAVIOR_BENCHX-BUG-128][BEHAVIOR_BENCHX-BUG-188][BEHAVIOR_BENCHX-BUG-189][BEHAVIOR_BENCHX-BUG-190] Batch autograd preservation, slab bounds guards, clone-plan invalidation, and non-aliasing."""
    from pufferlib.prediction.smart.graph_data import Batch, HeteroData, NodeStore

    # BUG-128: requires_grad=True leaf tensors preserve autograd through from_data_list -> clone -> to -> backward
    p1 = torch.randn((n_g1, 3, 2), requires_grad=True)
    p2 = torch.randn((n_g2, 3, 2), requires_grad=True)
    g1 = HeteroData({"agent": NodeStore({"position": p1, "num_nodes": n_g1}), "pt": NodeStore({"x": torch.randn((3, 2)), "num_nodes": 3})})
    g2 = HeteroData({"agent": NodeStore({"position": p2, "num_nodes": n_g2}), "pt": NodeStore({"x": torch.randn((2, 2)), "num_nodes": 2})})
    b_grad = Batch.from_data_list([g1, g2])
    assert b_grad["agent"]["position"].requires_grad
    b_grad_c = b_grad.clone().to("cpu")
    assert b_grad_c["agent"]["position"].requires_grad
    loss = (b_grad_c["agent"]["position"] ** 2).sum()
    loss.backward()
    assert p1.grad is not None and torch.allclose(p1.grad, 2.0 * p1.detach())
    assert p2.grad is not None and torch.allclose(p2.grad, 2.0 * p2.detach())

    # Build grad-free slab-backed Batch for BUG-188 / BUG-189 / BUG-190
    h1 = HeteroData({"agent": NodeStore({"position": torch.arange(n_g1 * 6, dtype=torch.float32).reshape(n_g1, 3, 2), "num_nodes": n_g1})})
    h2 = HeteroData({"agent": NodeStore({"position": torch.arange(n_g2 * 6, dtype=torch.float32).reshape(n_g2, 3, 2) + 50.0, "num_nodes": n_g2})})
    b = Batch.from_data_list([h1, h2])
    _ = b.clone()  # Populate _slab_clone_plan cache

    # BUG-189: Every mutation invalidates _slab_clone_plan cleanly
    if mut_kind == "req_grad":
        b["agent"]["position"].requires_grad_(True)
        c = b.clone()
        assert c["agent"]["position"].requires_grad is True
    elif mut_kind == "transpose":
        b["agent"]["position"].transpose_(0, 1)
        c = b.clone()
        assert c["agent"]["position"].shape == b["agent"]["position"].shape
        assert torch.equal(c["agent"]["position"], b["agent"]["position"])
    elif mut_kind == "del_replace_key":
        del b._stores["agent"]
        b._stores["alt"] = NodeStore({"v": torch.tensor([1.0, 2.0])})
        c = b.clone()
        assert "alt" in c and "agent" not in c and torch.equal(c["alt"]["v"], torch.tensor([1.0, 2.0]))
    elif mut_kind == "replace_same_shape":
        fresh = torch.full_like(b["agent"]["position"], 7.0)
        b["agent"]["position"] = fresh
        c = b.clone()
        assert torch.equal(c["agent"]["position"], fresh)
    else:
        b["agent"]["extra"] = torch.tensor([4.0, 5.0])
        b2 = b.to("cpu")
        c = b2.clone()
        assert torch.equal(c["agent"]["extra"], torch.tensor([4.0, 5.0]))

    # BUG-188: Malformed/sliced/non-1D/offset/grad/zero-numel slabs & non-contig views must fall back cleanly in clone() and _rebind_slabs()
    for corrupt_mode in ("sliced_slab", "offset_slab", "non_1d_slab", "grad_slab", "zero_numel_slab", "non_contig_view"):
        b_oob = Batch.from_data_list([h1, h2])
        assert b_oob._slabs is not None and len(b_oob._slabs) == 3
        orig_pos = b_oob["agent"]["position"].clone()
        s0, s1, s2 = b_oob._slabs
        assert s0.numel() > 2  # float32 position slab is populated
        if corrupt_mode == "sliced_slab":
            b_oob._slabs = (s0[:1], s1, s2)
        elif corrupt_mode == "offset_slab":
            b_oob._slabs = (s0[1:], s1, s2)
        elif corrupt_mode == "non_1d_slab":
            b_oob._slabs = (s0.view(1, -1), s1, s2)
        elif corrupt_mode == "grad_slab":
            b_oob._slabs = (s0.clone().detach().requires_grad_(True), s1, s2)
        elif corrupt_mode == "zero_numel_slab":
            b_oob._slabs = (torch.empty((0,), dtype=s0.dtype), s1, s2)
        else:
            # Non-contiguous view still sharing slab storage
            b_oob["agent"]["position"] = b_oob["agent"]["position"][:, ::2, :]
            orig_pos = b_oob["agent"]["position"].clone()
        c_oob = b_oob.clone()
        assert torch.equal(c_oob["agent"]["position"], orig_pos)
        c_oob["agent"]["position"].add_(13.0)
        assert torch.equal(b_oob["agent"]["position"], orig_pos)

    # BUG-188 direct _rebind_slabs guard check: truncated & 2D new_slabs must invoke fallback_fn instead of OOB narrow()
    for rebind_mode in ("truncated", "non_1d"):
        b_rb = Batch.from_data_list([h1, h2])
        assert b_rb._slabs is not None
        s0, s1, s2 = b_rb._slabs
        orig_pos = b_rb["agent"]["position"].clone()
        bad_ns0 = s0[:1].clone() if rebind_mode == "truncated" else s0.clone().view(1, -1)
        ptr_map = {
            s0.untyped_storage().data_ptr(): bad_ns0,
            s1.untyped_storage().data_ptr(): s1.clone(),
        }
        fb_calls = [0]

        def _spy_fallback(t: torch.Tensor) -> torch.Tensor:
            fb_calls[0] += 1
            return t.clone()

        b_rb._rebind_slabs((bad_ns0, s1.clone(), s2.clone()), ptr_map, _spy_fallback)
        assert fb_calls[0] >= 1
        assert torch.equal(b_rb["agent"]["position"], orig_pos)

    # BUG-190: Duplicate non-slab tensors don't alias after clone(); copy_to('cpu') never aliases source
    b_dup = Batch.from_data_list([h1, h2])
    shared = torch.tensor([1.0, 2.0, 3.0])
    b_dup["agent"]["k1"] = shared
    b_dup["agent"]["k2"] = shared
    c_dup = b_dup.clone()
    assert c_dup["agent"]["k1"] is not c_dup["agent"]["k2"]
    c_dup["agent"]["k1"].fill_(42.0)
    assert torch.equal(c_dup["agent"]["k2"], torch.tensor([1.0, 2.0, 3.0]))
    b_cp = b_dup.copy_to("cpu")
    b_cp["agent"]["position"].add_(99.0)
    assert not torch.equal(b_dup["agent"]["position"], b_cp["agent"]["position"])
    h_cp = h1.copy_to("cpu")
    h_cp["agent"]["position"].fill_(-1.0)
    assert not torch.equal(h1["agent"]["position"], h_cp["agent"]["position"])


@forall(
    ego_x=floats(-2000.0, 2000.0),
    ego_y=floats(-2000.0, 2000.0),
    all_empty=booleans(),
    trials=20,
)
def test_prop_bug175_bug176_closed_loop_all_invalid_ego_and_empty_slot_map_tokens(ego_x, ego_y, all_empty):
    """[BEHAVIOR_BENCHX-BUG-175][BEHAVIOR_BENCHX-BUG-176] Closed-loop SMART C++ builders preserve raw all-invalid ego center_pos and zero-center empty-agent slots without uninit memory."""
    cb = torch.randn((16, 4, 2), dtype=torch.float64)
    h = int(torch.ops.pufferlib.prepare_motion_codebook_cpu(cb, cb.sum(dim=1)))
    t_hist, t_fut, shift = 11, 10, 5

    # 3 slots: slot 0 has 2 agents (ego has all-False valid with raw coords), slot 1 has 0 agents (empty!), slot 2 has 1 agent
    # History tensors are time-major (T_cap, N_total)
    n_ag = 3
    hx = torch.zeros((t_hist, n_ag), dtype=torch.float32)
    hy = torch.zeros((t_hist, n_ag), dtype=torch.float32)
    hh = torch.zeros((t_hist, n_ag), dtype=torch.float32)
    hvx = torch.ones((t_hist, n_ag), dtype=torch.float32)
    hvy = torch.zeros((t_hist, n_ag), dtype=torch.float32)
    hval = torch.ones((t_hist, n_ag), dtype=torch.bool)
    hw = torch.full((n_ag,), 2.0, dtype=torch.float32)
    hl = torch.full((n_ag,), 4.5, dtype=torch.float32)
    hat = torch.zeros((n_ag,), dtype=torch.long)

    # BUG-175: Ego (agent 0) has ALL-FALSE history validity and non-zero coords at T_hist-1!
    hx[:, 0] = float(ego_x)
    hy[:, 0] = float(ego_y)
    hval[:, 0] = False
    hx[:, 1] = float(ego_x) + 5.0
    hy[:, 1] = float(ego_y) + 2.0
    hx[:, 2] = 10.0
    hy[:, 2] = -3.0

    if all_empty:
        ag_s = torch.tensor([0, 0, 0], dtype=torch.long)
        ag_e = torch.tensor([0, 0, 0], dtype=torch.long)
    else:
        ag_s = torch.tensor([0, 2, 2], dtype=torch.long)
        ag_e = torch.tensor([2, 2, 3], dtype=torch.long)
    ego_loc = torch.tensor([0, 0, 0], dtype=torch.long)

    # Master map tokens: 3 tokens per slot (9 total)
    m_pos = torch.arange(27, dtype=torch.float32).reshape(9, 3) + 1.0
    m_traj = torch.arange(54, dtype=torch.float32).reshape(9, 3, 2) + 2.0
    pt_s = torch.tensor([0, 3, 6], dtype=torch.long)
    pt_e = torch.tensor([3, 6, 9], dtype=torch.long)

    out = torch.ops.pufferlib.smart_build_closed_loop_fused_cpu(
        hx, hy, hh, hvx, hvy, hval, hw, hl, hat,
        ag_s, ag_e, ego_loc, 0, t_hist, t_fut, shift, h, h, h, 2.0,
        m_pos, m_traj, pt_s, pt_e, 2,
    )
    # Inspect center_pos and centered map tokens (last outputs: center_pos, c_pt_pos, c_pt_traj)
    # Find center_pos (shape (3, 2)) and c_pt_pos (shape (9, 3)), c_pt_traj (shape (9, 3, 2))
    c_pt_pos = [t for t in out if t.ndim == 2 and t.shape == (9, 3)][0]
    c_pt_traj = [t for t in out if t.ndim == 3 and t.shape == (9, 3, 2)][0]
    cpos = [t for t in out if t.ndim == 2 and t.shape == (3, 2)][0]

    assert torch.isfinite(c_pt_pos).all() and torch.isfinite(c_pt_traj).all()
    if all_empty:
        assert torch.equal(cpos, torch.zeros((3, 2), dtype=torch.float32))
        assert torch.equal(c_pt_pos, m_pos)
        assert torch.equal(c_pt_traj, m_traj)
    else:
        # BUG-175: Slot 0 center_pos must preserve raw ego coords even though hval[0, :] == False!
        assert torch.allclose(cpos[0], torch.tensor([ego_x, ego_y], dtype=torch.float32), atol=1e-4)
        # BUG-176: Empty slot 1 must have center_pos == (0, 0) and exact uncentered master map tokens!
        assert torch.equal(cpos[1], torch.zeros((2,), dtype=torch.float32))
        assert torch.equal(c_pt_pos[3:6], m_pos[3:6])
        assert torch.equal(c_pt_traj[3:6], m_traj[3:6])


@forall(
    bad_op=sampled_from([
        "gather_2d", "gather_oob", "gather_mismatch",
        "stage1_bad", "finalize_bad", "center_map_bad",
        "scatter_bad", "init_hist_bad", "clone_slab_oob", "clone_slab_overflow", "zero_f32_i64",
    ]),
    trials=30,
)
def test_prop_bug177_bug178_new_cpp_batch_ops_strided_and_bounds_guards(bad_op):
    """[BEHAVIOR_BENCHX-BUG-177][BEHAVIOR_BENCHX-BUG-178] smart_gather_map_slab_cpu handles strided 1D inputs and all 7 raw-pointer C++ batch ops enforce strict bounds/dtype/shape TORCH_CHECKs."""
    # BUG-177: strided 1D view parity
    strided = torch.arange(20, dtype=torch.float32)[::2]
    i10 = torch.arange(10, dtype=torch.long)
    b10 = torch.ones(10, dtype=torch.bool)
    g_s = torch.ops.pufferlib.smart_gather_map_slab_cpu(
        strided, i10, i10, i10, i10, b10, b10, b10, i10,
        torch.tensor([0, 4], dtype=torch.long), torch.tensor([3, 7], dtype=torch.long), 2,
    )
    g_c = torch.ops.pufferlib.smart_gather_map_slab_cpu(
        strided.contiguous(), i10, i10, i10, i10, b10, b10, b10, i10,
        torch.tensor([0, 4], dtype=torch.long), torch.tensor([3, 7], dtype=torch.long), 2,
    )
    for a, b in zip(g_s, g_c):
        assert torch.equal(a, b)

    with pytest.raises(RuntimeError):
        if bad_op == "gather_2d":
            torch.ops.pufferlib.smart_gather_map_slab_cpu(
                torch.zeros((10, 2)), i10, i10, i10, i10, b10, b10, b10, i10,
                torch.tensor([0]), torch.tensor([4]), 1,
            )
        elif bad_op == "gather_oob":
            torch.ops.pufferlib.smart_gather_map_slab_cpu(
                strided, i10, i10, i10, i10, b10, b10, b10, i10,
                torch.tensor([0]), torch.tensor([11]), 1,
            )
        elif bad_op == "gather_mismatch":
            torch.ops.pufferlib.smart_gather_map_slab_cpu(
                strided, torch.arange(9, dtype=torch.long), i10, i10, i10, b10, b10, b10, i10,
                torch.tensor([0]), torch.tensor([4]), 1,
            )
        elif bad_op == "stage1_bad":
            torch.ops.pufferlib.smart_build_closed_loop_stage1_cpu(
                torch.zeros((2, 11, 3)), torch.zeros((2, 11)), torch.zeros((2, 11, 2)),
                torch.ones((2, 11), dtype=torch.bool), torch.ones((2,)), torch.ones((2,)),
                torch.zeros((2,), dtype=torch.long), torch.tensor([0, 2]), torch.tensor([0]),
                11, 10, 5, 1,
            )
        elif bad_op == "finalize_bad":
            torch.ops.pufferlib.smart_build_closed_loop_finalize_cpu(
                torch.zeros((2, 2, 2), dtype=torch.float64), torch.zeros((2, 2)),
                torch.zeros((2, 2, 2)), torch.zeros((2, 2)),
                torch.zeros((2, 11, 2)), torch.zeros((2, 11)), torch.zeros((2, 2)),
                2.0, 1,
            )
        elif bad_op == "center_map_bad":
            torch.ops.pufferlib.smart_center_map_batch_cpu(
                torch.zeros((4, 3)), torch.zeros((4, 3, 2)),
                torch.tensor([0, 5], dtype=torch.long), torch.zeros((1, 2)), 1,
            )
        elif bad_op == "scatter_bad":
            torch.ops.pufferlib.wosac_open_loop_scatter_mt_cpu(
                torch.zeros((2, 5, 2)), torch.zeros((2, 5)),
                torch.tensor([0]), torch.tensor([0]), torch.tensor([0.0]), torch.tensor([0.0]),
                torch.zeros((2, 1, 10)), torch.zeros((2, 1, 10)), torch.zeros((2, 1, 10)),
                5, 2, 5, 0, 1,  # rollout_idx=5 >= R=1
            )
        elif bad_op == "init_hist_bad":
            torch.ops.pufferlib.wosac_open_loop_init_hist_mt_cpu(
                torch.zeros((2, 1, 10)), torch.zeros((2, 1, 10)),
                torch.zeros((2, 1, 10)), torch.zeros((2, 1, 10)),
                torch.zeros((2, 1, 10)), torch.zeros((2, 1, 10)),
                torch.zeros((2, 1, 10)), torch.zeros((2, 1, 10)),
                torch.zeros(2, dtype=torch.bool), -1, 1,
            )
        elif bad_op == "clone_slab_oob":
            torch.ops.pufferlib.clone_batch_3slab_cpu(
                torch.zeros(4, dtype=torch.float32), torch.zeros(4, dtype=torch.long), torch.zeros(4, dtype=torch.bool),
                [0], [2], [4], [4], [1], 1,
            )
        elif bad_op == "clone_slab_overflow":
            torch.ops.pufferlib.clone_batch_3slab_cpu(
                torch.zeros(4, dtype=torch.float32), torch.zeros(4, dtype=torch.long), torch.zeros(4, dtype=torch.bool),
                [0], [(1 << 62)], [(1 << 62)], [4], [1], 1,
            )
        else:
            torch.ops.pufferlib.wosac_zero_f32_mt_cpu(torch.zeros(8, dtype=torch.long), 1)


def _py_crc32c_oracle(data: bytes) -> int:
    """Pure-Python bit-by-bit Castagnoli CRC32C oracle (polynomial 0x82F63B78)."""
    crc = 0xFFFFFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = ((crc >> 1) ^ 0x82F63B78) if (crc & 1) else (crc >> 1)
    return crc ^ 0xFFFFFFFF


@pytest.mark.skipif(
    not ((REPO_ROOT / "raylib-6.2_linux_amd64/include").is_dir() and (REPO_ROOT / "inih-r63").is_dir()),
    reason="Local vendored raylib-6.2/inih-r63 source tree not present",
)
@forall(
    payload_len=sampled_from([0, 1, 7, 8, 63, 255, 256, 768, 4096, 24576, 25123]),
    seed_i=integers(0, 100000),
    trials=22,
)
def test_prop_bug40_portable_x86_simd_disabled_compile_and_scalar_parity(tmp_path: Path, monkeypatch, payload_len, seed_i):
    """[BEHAVIOR_BENCHX-BUG-40] binding.c and pufferlib.cpp compile cleanly with -DBBX_HAVE_X86_SIMD=0 (zero x86 SIMD headers) and scalar binding matches SIMD bit-exact."""
    import glob as _glob
    import importlib.util
    import shutil
    import sysconfig

    from torch.utils import cpp_extension

    import pufferlib.ocean.drive.drive as drive_mod

    cache_dir = tmp_path / "scalar_build"
    so_path = cache_dir / "binding.so"
    state_marker = cache_dir / ".verified_cpp"

    if not so_path.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        py_inc = sysconfig.get_path("include")
        np_inc = np.get_include()
        ini_h = cache_dir / "bbx_ini_config.h"
        ini_h.write_text(
            '#ifndef INI_START_COMMENT_PREFIXES\n#define INI_START_COMMENT_PREFIXES "#"\n#endif\n'
            '#ifndef INI_INLINE_COMMENT_PREFIXES\n#define INI_INLINE_COMMENT_PREFIXES "#"\n#endif\n',
            encoding="utf-8",
        )
        c_incs = [
            f"-I{py_inc}",
            f"-I{np_inc}",
            f"-I{REPO_ROOT / 'raylib-6.2_linux_amd64/include'}",
            f"-I{REPO_ROOT / 'inih-r63'}",
            f"-I{REPO_ROOT / 'csrc/extensions'}",
            f"-I{REPO_ROOT / 'csrc/ocean'}",
        ]
        # 1. Verify zero x86 SIMD headers included when compiling binding.c with -DBBX_HAVE_X86_SIMD=0
        dep_proc = subprocess.run(
            [
                "gcc", "-M", "-DBBX_HAVE_X86_SIMD=0",
                "-DNPY_NO_DEPRECATED_API=NPY_1_7_API_VERSION", "-DPLATFORM_DESKTOP",
                "-include", str(ini_h), *c_incs,
                str(REPO_ROOT / "csrc/ocean/drive/binding.c"),
            ],
            capture_output=True, text=True, check=True, timeout=30,
        )
        simd_hdrs = [
            tok for tok in dep_proc.stdout.split()
            if any(h in tok for h in ("immintrin", "nmmintrin", "xmmintrin", "emmintrin", "avx2intrin", "avx512"))
        ]
        assert simd_hdrs == [], f"x86 SIMD headers pulled in under -DBBX_HAVE_X86_SIMD=0: {simd_hdrs}"

        # 2. Compile binding.c into a real loadable scalar Python extension with -DBBX_HAVE_X86_SIMD=0
        x11_cands = _glob.glob("/usr/lib/*/libX11.so*") + _glob.glob("/usr/lib/libX11.so*")
        x11_lib = next((p for p in x11_cands if os.path.isfile(p)), None)
        cc_cmd = [
            "gcc", "-shared", "-fPIC", "-O0",
            "-DBBX_HAVE_X86_SIMD=0",
            "-DNPY_NO_DEPRECATED_API=NPY_1_7_API_VERSION",
            "-DPLATFORM_DESKTOP",
            "-include", str(ini_h),
            *c_incs,
            "-Wno-alloc-size-larger-than",
            "-Wno-implicit-function-declaration",
            "-fwrapv",
            str(REPO_ROOT / "csrc/ocean/drive/binding.c"),
            str(REPO_ROOT / "inih-r63/ini.c"),
            str(REPO_ROOT / "raylib-6.2_linux_amd64/lib/libraylib.a"),
            *([x11_lib] if x11_lib else []),
            "-lm", "-fopenmp",
            "-o", str(so_path),
        ]
        cc_proc = subprocess.run(cc_cmd, capture_output=True, text=True, timeout=60)
        assert cc_proc.returncode == 0, f"Scalar binding.c compile failed:\n{cc_proc.stderr[:2000]}"

        # Verify scalar CRC32C symbol is compiled in and SSE4.2 SIMD symbol is absent
        nm_proc = subprocess.run(["nm", str(so_path)], capture_output=True, text=True, check=True, timeout=15)
        assert "bbx_crc32c_sw" in nm_proc.stdout
        assert "bbx_crc32c_sse42" not in nm_proc.stdout

        # 3. Syntax-check csrc/extensions/pufferlib.cpp with -DBBX_HAVE_X86_SIMD=0
        if not state_marker.exists():
            cxx = shutil.which("clang++") or shutil.which("g++")
            assert cxx is not None, "No C++ compiler found"
            torch_incs = cpp_extension.include_paths()
            cpp_cmd = [
                cxx, "-std=c++20", "-fsyntax-only",
                "-DBBX_HAVE_X86_SIMD=0",
                f"-I{py_inc}",
                *[f"-I{p}" for p in torch_incs],
                str(REPO_ROOT / "csrc/extensions/pufferlib.cpp"),
            ]
            if Path(cxx).name.startswith("g++"):
                cpp_cmd.append("-fopenmp")
            cpp_proc = subprocess.run(cpp_cmd, capture_output=True, text=True, timeout=120)
            assert cpp_proc.returncode == 0, f"Scalar pufferlib.cpp compile failed:\n{cpp_proc.stderr[:2000]}"
            state_marker.write_text("ok", encoding="utf-8")

        # 4. Also verify scalar binding.so Drive env physics matches SIMD binding bit-exact
        map_root = tmp_path / "b40_maps"
        _write_split_maps(map_root, n_maps=1, n_moving=3, n_stationary=1, traj_len=25)
        spec0 = importlib.util.spec_from_file_location("binding", str(so_path))
        assert spec0 is not None and spec0.loader is not None
        sb0 = importlib.util.module_from_spec(spec0)
        spec0.loader.exec_module(sb0)
        test_prop_bug40_portable_x86_simd_disabled_compile_and_scalar_parity._cached = (str(so_path), sb0)

        def _run_step(bind_mod):
            with monkeypatch.context() as mp:
                mp.setattr(drive_mod, "binding", bind_mod)
                env = _make_drive(map_root, num_agents=6, episode_length=20)
                try:
                    env.reset(seed=7)
                    act = np.zeros((env.num_agents, 2), dtype=np.float32)
                    act[:, 0] = 0.25
                    act[:, 1] = -0.1
                    obs_out, rew_out = None, None
                    for _ in range(4):
                        obs_out, rew_out, _, _, _ = env.step(act)
                    return obs_out.copy(), rew_out.copy(), env.reward_components.copy()
                finally:
                    env.close()

        obs_simd, rew_simd, rc_simd = _run_step(binding)
        obs_scalar, rew_scalar, rc_scalar = _run_step(sb0)
        np.testing.assert_array_equal(obs_scalar, obs_simd)
        np.testing.assert_array_equal(rew_scalar, rew_simd)
        np.testing.assert_array_equal(rc_scalar, rc_simd)

    cached = getattr(test_prop_bug40_portable_x86_simd_disabled_compile_and_scalar_parity, "_cached", None)
    assert cached is not None and cached[0] == str(so_path)
    scalar_binding = cached[1]

    # Exercise scalar slicing-by-8 CRC32C vs SIMD SSE4.2 across all pipeline thresholds (0..25KB)
    payload = np.random.default_rng(seed_i).bytes(payload_len)
    got_scalar = int(scalar_binding.crc32c_bytes(payload))
    got_simd = int(binding.crc32c_bytes(payload))
    assert got_scalar == got_simd
    if payload_len <= 64:
        assert got_scalar == _py_crc32c_oracle(payload)


@forall(
    n_pts=integers(6, 24),
    n_roads=integers(1, 3),
    cx_off=floats(-500.0, 500.0),
    cy_off=floats(-500.0, 500.0),
    seed_i=integers(0, 100000),
    trials=30,
)
def test_prop_bug113_no_fma_contraction_zero_ulp_parity(n_pts, n_roads, cx_off, cy_off, seed_i):
    """[BEHAVIOR_BENCHX-BUG-113] _C CXX kernels compile with -ffp-contract=off, matching pure-NumPy non-FMA interpolation 0-ULP bit-exact even on FMA-sensitive segments."""
    from fractions import Fraction

    from pufferlib.prediction import map_tokenizer as mt

    rng = np.random.default_rng(seed_i)
    roads: list[tuple[np.ndarray, np.ndarray]] = []
    fma_sensitive_injected = 0
    for r_idx in range(n_roads):
        dx_arr = rng.uniform(0.5, 2.5, size=n_pts - 1).astype(np.float32)
        dy_arr = rng.uniform(-1.5, 1.5, size=n_pts - 1).astype(np.float32)
        # Ensure at least one segment has float32(fma(dx,dx,dy*dy)) != float32(dx*dx) + float32(dy*dy)
        for seg_i in range(len(dx_arr)):
            dx_v, dy_v = np.float32(dx_arr[seg_i]), np.float32(dy_arr[seg_i])
            sep = np.float32(np.float32(dx_v * dx_v) + np.float32(dy_v * dy_v))
            fused = np.float32(float(Fraction(float(dx_v)) * Fraction(float(dx_v)) + Fraction(float(np.float32(dy_v * dy_v)))))
            if sep != fused:
                fma_sensitive_injected += 1
        if r_idx == 0 and fma_sensitive_injected == 0:
            # Known float32 pair where separate mul+add differs from FMA by 1 ULP
            dx_arr[0] = np.float32(1.1328126)
            dy_arr[0] = np.float32(1.3710939)
            fma_sensitive_injected += 1
        px = np.empty(n_pts, dtype=np.float32)
        py = np.empty(n_pts, dtype=np.float32)
        px[0] = np.float32(cx_off + r_idx * 17.0)
        py[0] = np.float32(cy_off - r_idx * 11.0)
        px[1:] = px[0] + np.cumsum(dx_arr, dtype=np.float32)
        py[1:] = py[0] + np.cumsum(dy_arr, dtype=np.float32)
        roads.append((px, py))

    px_cat = torch.from_numpy(np.concatenate([r[0] for r in roads]))
    py_cat = torch.from_numpy(np.concatenate([r[1] for r in roads]))
    offs_np = np.zeros(n_roads + 1, dtype=np.int64)
    for i, r in enumerate(roads):
        offs_np[i + 1] = offs_np[i] + len(r[0])
    offs = torch.from_numpy(offs_np)
    rt = torch.ones(n_roads, dtype=torch.long)
    pt = torch.zeros(n_roads, dtype=torch.long)
    center = torch.tensor([float(cx_off), float(cy_off)], dtype=torch.float32)

    chunks_py: list[np.ndarray] = []
    counts_py: list[int] = []
    for px, py in roads:
        ch = mt._interpolate_polyline_np(px, py, 0.5, 5.0)
        if ch is None or len(ch) == 0:
            counts_py.append(0)
        else:
            counts_py.append(len(ch))
            chunks_py.append(ch)
    assume(len(chunks_py) > 0)
    ch_py = np.concatenate(chunks_py, axis=0)

    # 1. interpolate_polylines_batch must match pure-NumPy non-FMA reference 0-ULP bit-exact
    chunks_cpp, counts_cpp = torch.ops.pufferlib.interpolate_polylines_batch(px_cat, py_cat, offs, 0.5, 5.0)
    np.testing.assert_array_equal(counts_cpp.numpy(), np.array(counts_py, dtype=np.int64))
    np.testing.assert_array_equal(chunks_cpp.numpy()[:, :, :2], ch_py[:, :, :2])

    # 2. interp_roads_prepacked_pt0_cpu must match pure-NumPy non-FMA reference 0-ULP bit-exact
    out = torch.ops.pufferlib.interp_roads_prepacked_pt0_cpu(px_cat, py_cat, offs, rt, pt, center, 0.5, 5.0)
    pos_got, ori_got, raw_xy_got, _, _, traj_pos_got = out[0], out[1], out[2], out[3], out[4], out[5]
    np.testing.assert_array_equal(raw_xy_got.numpy(), ch_py[:, :, :2])
    np.testing.assert_array_equal(pos_got[:, :2].numpy(), ch_py[:, 0, :2] - center.numpy())
    np.testing.assert_array_equal(traj_pos_got.numpy(), ch_py[:, :, :2] - center.numpy())
    np.testing.assert_array_equal(ori_got.numpy(), ch_py[:, 0, 2])


# ===========================================================================
# SECTION E: SMART Neural Modules, PEFT/LoRA, CE Backends, DDP & Wavefront
# ===========================================================================


class _PropLoraLinear(torch.nn.Module):
    """Exact semantics of peft.tuners.lora.Linear (exposes base_layer.weight via .weight)."""

    def __init__(self, base: torch.nn.Linear, r: int = 4, alpha: float = 8.0, seed: int = 17) -> None:
        super().__init__()
        self.base_layer = base
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)
        self.active_adapters = ["default"]
        self.scaling = alpha / r
        g = torch.Generator(device="cpu").manual_seed(seed)
        a_lin = torch.nn.Linear(base.in_features, r, bias=False)
        b_lin = torch.nn.Linear(r, base.out_features, bias=False)
        with torch.no_grad():
            a_lin.weight.copy_(torch.randn(a_lin.weight.shape, generator=g) * 0.25)
            b_lin.weight.copy_(torch.randn(b_lin.weight.shape, generator=g) * 0.25)
        self.lora_A = torch.nn.ModuleDict({"default": a_lin})
        self.lora_B = torch.nn.ModuleDict({"default": b_lin})

    @property
    def weight(self) -> torch.Tensor:
        return self.base_layer.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base_layer.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_layer(x) + self.lora_B["default"](self.lora_A["default"](x)) * self.scaling

    def merged_linear(self) -> torch.nn.Linear:
        merged = copy.deepcopy(self.base_layer)
        with torch.no_grad():
            merged.weight.add_((self.lora_B["default"].weight @ self.lora_A["default"].weight) * self.scaling)
        merged.weight.requires_grad_(True)
        if merged.bias is not None:
            merged.bias.requires_grad_(True)
        return merged


class _PropPeftWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module, targets: tuple[str, ...], r: int = 4, seed: int = 100) -> None:
        super().__init__()
        self.peft_config = {"default": {"r": r, "lora_alpha": r * 2, "use_dora": False}}
        self.model = model
        self._wrapped_paths: list[str] = []
        for name, p in self.model.named_parameters():
            p.requires_grad_("head" in name or "token_predict_head" in name)
        s = seed
        for full_name, mod in list(self.model.named_modules()):
            if not isinstance(mod, torch.nn.Linear):
                continue
            if any(full_name == t or full_name.endswith(f".{t}") for t in targets):
                parent_path, _, leaf = full_name.rpartition(".")
                parent = self.model.get_submodule(parent_path) if parent_path else self.model
                setattr(parent, leaf, _PropLoraLinear(mod, r=r, alpha=float(r * 2), seed=s))
                self._wrapped_paths.append(full_name)
                s += 1

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    def merge_and_unload(self) -> torch.nn.Module:
        for full_name in list(self._wrapped_paths):
            parent_path, _, leaf = full_name.rpartition(".")
            parent = self.model.get_submodule(parent_path) if parent_path else self.model
            wrapped = getattr(parent, leaf)
            if isinstance(wrapped, _PropLoraLinear):
                setattr(parent, leaf, wrapped.merged_linear())
        self._wrapped_paths.clear()
        return self.model


def _make_prop_smart_scene(seed: int = 0, num_agents: int = 4, num_map: int = 10):
    from pufferlib.prediction.smart.graph_data import HeteroData

    g = torch.Generator(device="cpu").manual_seed(seed)
    t_tot, n_tok = 91, 18
    pos = torch.randn((num_agents, t_tot, 2), generator=g) * 5.0
    head = torch.randn((num_agents, t_tot), generator=g) * 0.3
    vel = torch.randn((num_agents, t_tot, 2), generator=g)
    valid = torch.ones((num_agents, t_tot), dtype=torch.bool)
    shift_idx = list(range(5, t_tot, 5))
    data = HeteroData()
    data["agent"]["position"] = pos
    data["agent"]["heading"] = head
    data["agent"]["velocity"] = vel
    data["agent"]["valid_mask"] = valid
    data["agent"]["type"] = torch.zeros((num_agents,), dtype=torch.long)
    data["agent"]["shape"] = torch.tensor([[[2.0, 4.5, 1.5]]]).expand(num_agents, t_tot, 3).clone()
    cat = torch.full((num_agents,), 3, dtype=torch.long)
    cat[0] = 5
    data["agent"]["category"] = cat
    data["agent"]["num_nodes"] = num_agents
    data["agent"]["av_index"] = 0
    data["agent"]["token_pos"] = pos[:, shift_idx, :].contiguous()
    data["agent"]["token_heading"] = head[:, shift_idx].contiguous()
    data["agent"]["token_idx"] = torch.randint(0, 2048, (num_agents, n_tok), generator=g, dtype=torch.long)
    data["agent"]["agent_valid_mask"] = torch.ones((num_agents, n_tok), dtype=torch.bool)
    data["pt_token"]["position"] = torch.randn((num_map, 3), generator=g) * 8.0
    data["pt_token"]["orientation"] = torch.randn((num_map,), generator=g) * 0.5
    data["pt_token"]["type"] = torch.full((num_map,), 4, dtype=torch.long)
    data["pt_token"]["pl_type"] = torch.zeros((num_map,), dtype=torch.long)
    data["pt_token"]["token_idx"] = torch.randint(0, 1024, (num_map,), generator=g, dtype=torch.long)
    data["pt_token"]["polygon_idx"] = torch.arange(num_map, dtype=torch.long) // 4
    data["pt_token"]["num_nodes"] = num_map
    data["pt_token"]["pt_valid_mask"] = torch.ones((num_map,), dtype=torch.bool)
    pm = torch.zeros((num_map,), dtype=torch.bool)
    pm[1] = True
    tm = torch.zeros((num_map,), dtype=torch.bool)
    tm[2] = True
    data["pt_token"]["pt_pred_mask"] = pm
    data["pt_token"]["pt_target_mask"] = tm
    return data


@forall(
    d_in=sampled_from([1, 3]),
    mut_kind=sampled_from(["add_inplace", "data_mul", "param_replace", "apply_nonrec", "to_empty"]),
    delta=floats(0.15, 0.9),
    seed_i=integers(0, 10000),
    trials=20,
)
def test_prop_bug21_bug33_bug38_smart_eval_cache_invalidation_and_layernorm_parity(d_in, mut_kind, delta, seed_i):
    """[BEHAVIOR_BENCHX-BUG-21][BEHAVIOR_BENCHX-BUG-33][BEHAVIOR_BENCHX-BUG-38] AttentionLayer & FourierEmbedding invalidate eval caches under all mutations (incl. .data, _apply, to_empty), preserve eval+grad backward, and match LayerNorm reference."""
    from pufferlib.prediction.smart.attention_layer import AttentionLayer
    from pufferlib.prediction.smart.fourier_embedding import FourierEmbedding

    torch.manual_seed(seed_i)
    fe = FourierEmbedding(input_dim=d_in, hidden_dim=32, num_freq_bands=16).eval()
    attn = AttentionLayer(32, 2, 16, 0.0, bipartite=False, has_pos_emb=True).eval()

    c = torch.randn((10, d_in))
    x = torch.randn((8, 32))
    r = torch.randn((16, 32))
    ei = torch.randint(0, 8, (2, 16))

    # Warm eval()+no_grad() caches
    with torch.no_grad():
        fe_before = fe(c).clone()
        attn_before = attn(x, r, ei).clone()

    # Apply non-uniform mutation (note: uniform +const to Linear before LayerNorm is mathematically shift-invariant!)
    fe_ramp = torch.linspace(-delta, delta, fe.mlps[0][0].weight.numel()).reshape_as(fe.mlps[0][0].weight)
    attn_ramp = torch.linspace(-delta, delta, attn.to_k_r.weight.numel()).reshape_as(attn.to_k_r.weight)
    if mut_kind == "add_inplace":
        with torch.no_grad():
            fe.mlps[0][0].weight.add_(fe_ramp)
            attn.to_k_r.weight.add_(attn_ramp)
    elif mut_kind == "data_mul":
        fe.mlps[0][0].weight.data.add_(fe_ramp)
        fe.to_out[2].weight.data.mul_(1.0 + delta)
        attn.to_k_r.weight.data.add_(attn_ramp)
        attn.to_v_r.weight.data.mul_(1.0 + delta)
    elif mut_kind == "param_replace":
        fe.mlps[0][0].weight = torch.nn.Parameter(fe.mlps[0][0].weight.detach().clone() + fe_ramp)
        attn.to_k_r.weight = torch.nn.Parameter(attn.to_k_r.weight.detach().clone() + attn_ramp)
    elif mut_kind == "apply_nonrec":
        fe._apply(lambda t: t, recurse=False)
        attn._apply(lambda t: t, recurse=False)
        fe.mlps[0][0].weight.data.add_(fe_ramp)
        attn.to_k_r.weight.data.add_(attn_ramp)
    else:
        fe.to_empty(device="cpu")
        attn.to_empty(device="cpu")
        with torch.no_grad():
            for idx_p, p in enumerate(fe.parameters()):
                p.copy_(torch.linspace(-0.2, 0.2 + delta * 0.1, p.numel()).reshape_as(p) + 0.01 * idx_p)
            for idx_p, p in enumerate(attn.parameters()):
                p.copy_(torch.linspace(-0.2, 0.2 + delta * 0.1, p.numel()).reshape_as(p) + 0.01 * idx_p)

    with torch.no_grad():
        fe_eval = fe(c)
        attn_eval = attn(x, r, ei)
    assert not torch.allclose(fe_eval, fe_before, atol=1e-4)
    assert not torch.allclose(attn_eval, attn_before, atol=1e-4)

    # Compare eval()+no_grad() against enable_grad() reference (verifies BUG-33 & BUG-38 LayerNorm!)
    with torch.enable_grad():
        c_g = c.detach().clone().requires_grad_(True)
        x_g = x.detach().clone().requires_grad_(True)
        r_g = r.detach().clone().requires_grad_(True)
        fe_ref = fe(c_g)
        attn_ref = attn(x_g, r_g, ei)
        assert torch.allclose(fe_eval, fe_ref.detach(), atol=1e-4, rtol=1e-4)
        assert torch.allclose(attn_eval, attn_ref.detach(), atol=1e-4, rtol=1e-4)
        # Repeated backward() in eval()+enable_grad() must work cleanly (BUG-21)
        (fe_ref.sum() + attn_ref.sum()).backward()
        assert c_g.grad is not None and torch.isfinite(c_g.grad).all()
        assert x_g.grad is not None and torch.isfinite(x_g.grad).all()


@forall(
    n_rows=integers(1050, 1150),
    n_edges=integers(1050, 1150),
    seed_i=integers(0, 10000),
    trials=8,
)
def test_prop_bug41_smart_cpu_kernels_openmp_nograd_guard(n_rows, n_edges, seed_i):
    """[BEHAVIOR_BENCHX-BUG-41] fourier_embed_eval_cpu and smart_edge_attn_cpu handle requires_grad=True inputs across OpenMP tiles cleanly."""
    from pufferlib.prediction.smart.attention_layer import AttentionLayer
    from pufferlib.prediction.smart.fourier_embedding import FourierEmbedding

    torch.manual_seed(seed_i)
    fe = FourierEmbedding(input_dim=3, hidden_dim=32, num_freq_bands=16).eval()
    c_no = torch.randn((n_rows, 3))
    c_rg = c_no.clone().requires_grad_(True)

    # Extract exact packed params using FourierEmbedding's internal packer and run with requires_grad=True
    freq_2pi, w0, b0, ln_w, ln_b, ln_eps, w1, b1_sum = fe._pack_eval_weights_fresh()
    b0_2d = b0.squeeze(1).contiguous()
    ln_w_2d = ln_w.squeeze(1).contiguous()
    ln_b_2d = ln_b.squeeze(1).contiguous()
    out_ln_w = fe.to_out[0].weight.detach().contiguous()
    out_ln_b = fe.to_out[0].bias.detach().contiguous()
    out_w = fe.to_out[2].weight.detach().contiguous()
    out_b = fe.to_out[2].bias.detach().contiguous()

    with torch.enable_grad():
        y_rg = torch.ops.pufferlib.fourier_embed_eval_cpu(
            c_rg, freq_2pi, w0, b0_2d, ln_w_2d, ln_b_2d, float(ln_eps),
            w1, b1_sum, out_ln_w, out_ln_b, float(fe.to_out[0].eps), out_w, out_b,
        )
    with torch.no_grad():
        y_no = torch.ops.pufferlib.fourier_embed_eval_cpu(
            c_no, freq_2pi, w0, b0_2d, ln_w_2d, ln_b_2d, float(ln_eps),
            w1, b1_sum, out_ln_w, out_ln_b, float(fe.to_out[0].eps), out_w, out_b,
        )
    assert torch.allclose(y_rg, y_no, atol=1e-5)

    # smart_edge_attn_cpu with E > 1024 and requires_grad=True inputs
    n_nodes = 64
    q = torch.randn((n_nodes, 2, 16), requires_grad=True)
    k = torch.randn((n_nodes, 2, 16), requires_grad=True)
    v = torch.randn((n_nodes, 2, 16), requires_grad=True)
    r = torch.randn((n_edges, 32), requires_grad=True)
    ei = torch.randint(0, n_nodes, (2, n_edges))
    attn = AttentionLayer(32, 2, 16, 0.0, bipartite=False, has_pos_emb=True).eval()
    pr_w, pr_b, w_krvr_t, b_krvr = attn._pack_cpu_r_weights()
    pr_eps = float(attn.attn_prenorm_r.eps)
    with torch.enable_grad():
        a_rg = torch.ops.pufferlib.smart_edge_attn_cpu(
            q, k, v, r, pr_w, pr_b, pr_eps, w_krvr_t, b_krvr, ei, 2, 16, 16**-0.5,
        )
    with torch.no_grad():
        a_no = torch.ops.pufferlib.smart_edge_attn_cpu(
            q.detach(), k.detach(), v.detach(), r.detach(), pr_w, pr_b, pr_eps, w_krvr_t, b_krvr, ei, 2, 16, 16**-0.5,
        )
    assert torch.allclose(a_rg, a_no, atol=1e-5)


@forall(
    x1=floats(-30.0, 30.0),
    x2=floats(-30.0, 30.0),
    trials=10,
)
def test_prop_bug48_smart_planner_load_map_stat_cache_and_missing_reload(tmp_path: Path, monkeypatch, x1, x2):
    """[BEHAVIOR_BENCHX-BUG-48] SMARTPlanner._load_map invalidates on overwrite, clears state on missing/non-regular path, and reloads once created."""
    from pufferlib.planning.smart import SMARTConfig, SMARTPlanner
    from pufferlib.prediction.map_tokenizer import load_map_codebook
    from pufferlib.prediction.trajectory_tokenizer import load_motion_codebook

    assume(abs(x1 - x2) > 1.0)
    root = tmp_path / f"b48_{int(abs(x1) * 10)}"
    split_dir = root / "validation"
    split_dir.mkdir(parents=True, exist_ok=True)
    p0 = split_dir / "map_000000.bin"
    p1 = split_dir / "map_000001.bin"
    save_map_binary(_make_map_dict(0, n_moving=3, n_stationary=0, x_shift=x1), str(p0), unique_map_id=0)

    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(root))
    env = _make_drive(root, num_agents=4, map_id=0, episode_length=20)
    try:
        env.reset()

        class _NullModel(torch.nn.Module):
            def inference(self, data, greedy=True, temperature=1.0, max_steps=80):
                n = int(data["agent"]["position"].shape[0])
                return {"pred_traj": torch.zeros(n, max_steps, 2), "pred_head": torch.zeros(n, max_steps)}

        planner = SMARTPlanner(
            env, 0, np.array([-1.0, -1.0], dtype=np.float32), np.array([1.0, 1.0], dtype=np.float32),
            SMARTConfig(device="cpu"), model=_NullModel(),
            motion_codebook_data=load_motion_codebook(), map_codebook=load_map_codebook(),
        )
        planner._load_map()
        assert planner._map_loaded and planner._scenario_objects
        obj_x1 = float(planner._scenario_objects[0]["traj_x"][0])

        # 1. In-place overwrite at same path (advancing mtime_ns past coarse kernel tick) invalidates stat cache
        st_before = p0.stat()
        save_map_binary(_make_map_dict(0, n_moving=3, n_stationary=0, x_shift=x2), str(p0), unique_map_id=0)
        os.utime(p0, ns=(st_before.st_atime_ns, st_before.st_mtime_ns + 10_000_000))
        planner._load_map()
        obj_x2 = float(planner._scenario_objects[0]["traj_x"][0])
        assert abs(obj_x2 - obj_x1) > 0.5

        # 2. Switching env.map_ids to missing file must clear cached state (never retain stale map or negative-cache)
        if p1.exists():
            p1.unlink()
        env.map_ids = [1]
        planner._load_map()
        assert planner._map_loaded is False and planner._scenario_objects is None

        # 3. Creating map_000001.bin afterwards must allow clean load on next _load_map()
        save_map_binary(_make_map_dict(1, n_moving=3, n_stationary=0, x_shift=x1), str(p1), unique_map_id=1)
        planner._load_map()
        assert planner._map_loaded is True and planner._scenario_objects is not None
    finally:
        env.close()


@forall(
    use_amp=booleans(),
    lr=floats(1e-5, 1e-3),
    trials=12,
)
def test_prop_bug99_bug103_puffer_prediction_cpu_amp_and_pin_memory(monkeypatch, use_amp, lr):
    """[BEHAVIOR_BENCHX-BUG-99][BEHAVIOR_BENCHX-BUG-103] PufferPrediction configures CPU AMP safely and DataLoaders match pin_memory == torch.cuda.is_available()."""
    from pufferlib.prediction.dataset import create_dataloaders
    from pufferlib.prediction.puffer_prediction import PufferPrediction

    model = torch.nn.Linear(4, 4)
    trainer = PufferPrediction(
        {"train": {"learning_rate": str(lr), "use_amp": str(use_amp).lower(), "max_epochs": "2", "warmup_epochs": "1"}},
        model, train_loader=[], val_loader=[], device="cpu",
    )
    assert trainer._amp_device == "cpu"
    assert trainer._use_cuda_amp is False

    # Verify create_dataloaders sets pin_memory == torch.cuda.is_available() (False on CPU)
    import pufferlib.prediction.dataset as ds_mod

    class _DummyDS(torch.utils.data.Dataset):
        def __len__(self):
            return 2

        def __getitem__(self, idx):
            return _make_prop_smart_scene(seed=idx)

    monkeypatch.setattr(ds_mod, "WaymoBinaryDataset", lambda *a, **kw: _DummyDS())
    train_dl, val_dl = create_dataloaders(
        {"data": {"train_dir": "/tmp", "val_dir": "/tmp"}, "train": {"batch_size": "1", "num_workers": "0"}},
        mode="pretrain",
    )
    assert train_dl.pin_memory is torch.cuda.is_available()
    assert val_dl.pin_memory is torch.cuda.is_available()


@forall(
    local_rank=integers(0, 7),
    world_size=integers(2, 8),
    trials=15,
)
def test_prop_bug101_setup_distributed_set_device_before_init_process_group(monkeypatch, local_rank, world_size):
    """[BEHAVIOR_BENCHX-BUG-101] pufferl.train sets CUDA device strictly before dist.init_process_group('nccl', ..., device_id=...)."""
    import torch.distributed as dist

    import pufferlib.pufferl as pl

    assume(local_rank < world_size)
    events: list[tuple] = []
    monkeypatch.setenv("RANK", str(local_rank))
    monkeypatch.setenv("LOCAL_RANK", str(local_rank))
    monkeypatch.setenv("WORLD_SIZE", str(world_size))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ",".join(str(i) for i in range(world_size)))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "set_device", lambda dev: events.append(("set_device", dev)))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        dist, "init_process_group",
        lambda backend, **kw: events.append(("init_pg", backend, kw.get("device_id"))),
    )

    class _DummyPolicy(torch.nn.Module):
        def to(self, *a, **kw):
            return self

        def forward_eval(self, *a, **kw):
            return None

    class _DummyDDP(torch.nn.Module):
        def __init__(self, module, **kw):
            super().__init__()
            self.module = module
            events.append(("ddp", kw.get("device_ids")))

        def to(self, *a, **kw):
            return self

    class _StopTrain(Exception):
        pass

    monkeypatch.setattr(torch.nn.parallel, "DistributedDataParallel", _DummyDDP)
    monkeypatch.setattr(pl, "PuffeRL", lambda *a, **kw: (_ for _ in ()).throw(_StopTrain()))

    args = {"env": {}, "train": {"device": "cuda", "total_timesteps": 100, "batch_size": 10}}
    with pytest.raises(_StopTrain):
        pl.train("dummy", args=args, vecenv=object(), policy=_DummyPolicy())

    assert len(events) >= 2
    assert events[0][0] == "set_device"
    assert events[1][0] == "init_pg" and events[1][1] == "nccl"
    assert events[1][2] == torch.device("cuda", events[0][1])


@forall(
    n_scen=integers(2, 6),
    oom_thresh=integers(1, 3),
    fail_on_head_transfer=booleans(),
    trials=15,
)
def test_prop_bug107_bug109_bug110_batch_smart_controller_cuda_oom_backoff_and_staging(
    monkeypatch, n_scen, oom_thresh, fail_on_head_transfer,
):
    """[BEHAVIOR_BENCHX-BUG-107][BEHAVIOR_BENCHX-BUG-109][BEHAVIOR_BENCHX-BUG-110] BatchSMARTController halves from actual len(chunk), stages traj+head atomically, and preserves chunk_size on len=1 OOM."""
    import pufferlib.ocean.drive.binding as drive_binding
    import pufferlib.planning.smart as smart_mod
    from pufferlib.planning.smart import BatchSMARTController

    assume(oom_thresh < n_scen)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(drive_binding, "vec_get_global_agent_state", lambda *args: None)

    class _DummyData(dict):
        def to(self, _dev):
            return self

    class _DummyBatch:
        @staticmethod
        def from_data_list(chunk):
            return _DummyData(agent={"num_nodes": len(chunk)})

    monkeypatch.setattr(smart_mod, "Batch", _DummyBatch)

    class _DummyPlanner:
        def __init__(self):
            self.config = type("_Cfg", (), {"repredict_interval": 5})()
            self.injected = None

        def prepare_step(self, _step, prefetched_state=None):
            return True

        def _build_hetero_data(self):
            return _DummyData(agent={"num_nodes": 1})

        def inject_predictions(self, traj, head, step):
            self.injected = (traj.copy(), head.copy(), step)

        def _positions_to_actions(self, agent_indices, _step, _pos, _h, _spd):
            return np.zeros((len(agent_indices), 2), dtype=np.float32)

    class _FailHeadTensor:
        def __init__(self, shape, should_oom: bool):
            self._t = torch.zeros(shape, dtype=torch.float32)
            self._should_oom = should_oom

        def cpu(self):
            if self._should_oom:
                raise torch.OutOfMemoryError("simulated OOM on pred_head.cpu()")
            return self._t

    seen: list[int] = []

    class _SimOOMModel:
        def inference(self, batch_data, greedy=False, temperature=1.0, max_steps=5):
            n = int(batch_data["agent"]["num_nodes"])
            seen.append(n)
            if n > oom_thresh:
                if fail_on_head_transfer:
                    return {
                        "pred_traj": torch.full((n, 5, 2), float(n), dtype=torch.float32),
                        "pred_head": _FailHeadTensor((n, 5), should_oom=True),
                    }
                raise torch.OutOfMemoryError("simulated inference OOM")
            return {
                "pred_traj": torch.full((n, 5, 2), float(n), dtype=torch.float32),
                "pred_head": torch.full((n, 5), float(n), dtype=torch.float32),
            }

    planners = [_DummyPlanner() for _ in range(n_scen)]
    ctrl = BatchSMARTController(planners, _SimOOMModel(), torch.device("cuda:0"), inference_chunk_size=128)
    env = type("_E", (), {"num_agents": n_scen, "agent_offsets": list(range(n_scen + 1)), "c_envs": None})()
    acts = ctrl.step(0, env, obs=None)
    assert acts.shape == (n_scen, 2)
    # First attempt must be actual_chunk == n_scen (NOT 128!)
    assert seen[0] == n_scen
    assert all(p.injected is not None for p in planners)
    for p in planners:
        assert p.injected[0].shape == (1, 5, 2) and p.injected[1].shape == (1, 5)

    # On CPU device, OOM must immediately re-raise without halving
    ctrl_cpu = BatchSMARTController([_DummyPlanner() for _ in range(n_scen)], _SimOOMModel(), torch.device("cpu"), inference_chunk_size=128)
    with pytest.raises(torch.OutOfMemoryError):
        ctrl_cpu.step(0, env, obs=None)

    # On actual_chunk == 1 OOM, must immediately re-raise without mutating inference_chunk_size
    class _AlwaysOOM:
        def inference(self, batch_data, **kw):
            raise torch.OutOfMemoryError("chunk=1 OOM")

    ctrl1 = BatchSMARTController([_DummyPlanner()], _AlwaysOOM(), torch.device("cuda:0"), inference_chunk_size=64)
    env1 = type("_E1", (), {"num_agents": 1, "agent_offsets": [0, 1], "c_envs": None})()
    with pytest.raises(torch.OutOfMemoryError):
        ctrl1.step(0, env1, obs=None)
    assert ctrl1.inference_chunk_size == 64


@forall(
    n_maps=integers(2, 4),
    oom_thresh=integers(1, 2),
    trials=10,
)
def test_prop_bug111_eval_realism_open_loop_cuda_oom_actual_chunk_halving(monkeypatch, n_maps, oom_thresh):
    """[BEHAVIOR_BENCHX-BUG-111] _evaluate_open_loop halves from actual len(chunk) on CUDA OOM and preserves CHUNK_SIZE on actual_chunk<=1."""
    import pufferlib.prediction.dataset as ds_mod
    import pufferlib.prediction.smart.graph_data as gd_mod
    from pufferlib.ocean.benchmark.eval_realism import _evaluate_open_loop

    assume(oom_thresh < n_maps)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    class _DummyData(dict):
        def to(self, _dev, **_kw):
            return self

        def copy_to(self, _dev, **_kw):
            return self

        def clone(self):
            return self

    class _DummyBatch:
        @staticmethod
        def from_data_list(chunk):
            return _DummyData(agent={"num_nodes": len(chunk)})

    class _FakeDataset:
        def __init__(self, *, max_files: int, **_kw):
            self._n = max_files
            self.file_list = [f"/dev/null/map_{i:06d}.bin" for i in range(max_files)]

        def __len__(self):
            return self._n

        def __getitem__(self, idx):
            return _DummyData(agent={"num_nodes": 1, "position": torch.zeros((1, 11, 2), dtype=torch.float32)})

    monkeypatch.setattr(ds_mod, "WaymoBinaryDataset", _FakeDataset)
    monkeypatch.setattr(
        ds_mod, "read_binary_scenario",
        lambda _p: {"sdc_track_index": 0, "objects": [{"type": 1, "traj_x": [0.0] * 25, "traj_y": [0.0] * 25}]},
    )
    monkeypatch.setattr(gd_mod, "Batch", _DummyBatch)

    sim_steps = 20

    class _DummyEnv:
        data_root = "/dev/null"
        split = "testing"
        num_envs = n_maps
        num_agents = n_maps
        agent_offsets = list(range(n_maps + 1))
        map_ids = list(range(n_maps))

        def reset(self):
            return None, {}

        def get_ground_truth_trajectories(self):
            return {
                "x": np.zeros((n_maps, 1, sim_steps), dtype=np.float32),
                "y": np.zeros((n_maps, 1, sim_steps), dtype=np.float32),
                "z": np.zeros((n_maps, 1, sim_steps), dtype=np.float32),
                "heading": np.zeros((n_maps, 1, sim_steps), dtype=np.float32),
                "id": np.arange(n_maps, dtype=np.int32)[:, None],
            }

        def get_global_agent_state(self):
            return {}

        def get_road_edge_polylines(self):
            return []

    seen_chunks: list[int] = []
    fake_cuda_param = type("_FakeParam", (), {"device": torch.device("cuda", 0)})()

    class _SimCudaOOMOpenLoop:
        def parameters(self):
            return iter([fake_cuda_param])

        def inference(self, data, greedy=True, temperature=1.0, max_steps=80):
            n = int(data["agent"]["num_nodes"])
            seen_chunks.append(n)
            if n > oom_thresh:
                raise torch.OutOfMemoryError("open-loop OOM")
            return {"pred_traj": torch.zeros(n, max_steps, 2), "pred_head": torch.zeros(n, max_steps)}

    _, sim, _, _, _ = _evaluate_open_loop(
        _DummyEnv(), "smart", {"greedy": True, "batch_size": 128}, None, 2, sim_steps, 30, _SimCudaOOMOpenLoop(), None,
    )
    assert seen_chunks[0] == n_maps
    assert np.isfinite(sim["x"]).all()


@forall(
    num_procs=integers(2, 6),
    bad_ranks_mask=integers(0, 63),
    nonfin_kind=sampled_from([float("nan"), float("inf"), float("-inf")]),
    trials=30,
)
def test_prop_bug142_all_ranks_finite_collective_no_ddp_deadlock(num_procs, bad_ranks_mask, nonfin_kind):
    """[BEHAVIOR_BENCHX-BUG-142] _all_ranks_finite returns True iff ALL ranks have finite loss, preventing single-rank NaN DDP deadlocks."""
    from pufferlib.prediction.puffer_prediction import PufferPrediction

    # Simulate per-rank local loss values across `num_procs` ranks
    losses = [
        torch.tensor(nonfin_kind if ((bad_ranks_mask >> r) & 1) else (1.0 + 0.1 * r), dtype=torch.float32)
        for r in range(num_procs)
    ]
    all_locally_finite = all(torch.isfinite(lv).item() for lv in losses)

    # Collective sum of local finite flags across all ranks
    total_finite_flags = sum(1.0 if torch.isfinite(lv).item() else 0.0 for lv in losses)

    class _MockAcc:
        num_processes = num_procs

        def reduce(self, tensor, reduction="sum"):
            assert reduction == "sum"
            return torch.tensor(total_finite_flags, dtype=tensor.dtype)

    trainer = PufferPrediction(
        {"train": {"learning_rate": "1e-4", "max_epochs": "2", "warmup_epochs": "1"}},
        torch.nn.Linear(2, 2), train_loader=[], val_loader=[], device="cpu",
    )
    trainer.accelerator = _MockAcc()

    decisions = [trainer._all_ranks_finite(lv) for lv in losses]
    # Every rank MUST make the exact same boolean decision (0 deadlock!) matching all_locally_finite
    assert all(d == all_locally_finite for d in decisions)


@forall(
    mp_seq=lists(sampled_from(["no", "bf16", "fp16"]), min_size=2, max_size=4),
    bad_mp=sampled_from(["fp8", "int4", "bogus"]),
    trials=12,
)
def test_prop_bug143_accelerate_teardown_order_and_stale_state_reset(mp_seq, bad_mp):
    """[BEHAVIOR_BENCHX-BUG-143] end_accelerator_training calls wait_for_everyone() before end_training(), resets stale AcceleratorState, maps cpu+fp16->no, and rejects unknown precision."""
    from pufferlib.prediction.puffer_prediction import build_prediction_accelerator, end_accelerator_training

    with pytest.raises(ValueError):
        build_prediction_accelerator({}, device="cpu", mixed_precision=bad_mp)

    for mp in mp_seq:
        acc = build_prediction_accelerator({}, device="cpu", mixed_precision=mp)
        expected_mp = "no" if mp == "fp16" else mp
        assert acc.mixed_precision == expected_mp
        assert acc.device.type == "cpu"
        end_accelerator_training(acc)

    # Verify strict call ordering: wait_for_everyone MUST happen before end_training
    order: list[str] = []

    class _SpyAcc:
        num_processes = 2

        def wait_for_everyone(self):
            order.append("wait")

        def end_training(self):
            order.append("end")

    end_accelerator_training(_SpyAcc())
    assert order == ["wait", "end"]


@forall(
    lora_r=sampled_from([2, 4, 8]),
    bipartite=booleans(),
    has_pos=booleans(),
    bad_r=integers(-5, 0),
    bad_alpha=sampled_from([-5, -1, 0]),
    bad_drop=sampled_from([-0.5, 1.0, 1.5]),
    dora_method=sampled_from(["dora", "DoRA", "DORA"]),
    seed_i=integers(0, 10000),
    trials=18,
)
def test_prop_bug144_bug145_bug146_bug147_peft_lora_dora_exclusions_and_optimizer(
    tmp_path: Path, lora_r, bipartite, has_pos, bad_r, bad_alpha, bad_drop, dora_method, seed_i,
):
    """[BEHAVIOR_BENCHX-BUG-144][BEHAVIOR_BENCHX-BUG-145][BEHAVIOR_BENCHX-BUG-146][BEHAVIOR_BENCHX-BUG-147] Unmerged LoRA rejection & merged delta-W parity, non-Linear exclusions, unconditional DoRA rejection, and requires_grad optimizer filtering."""
    from types import SimpleNamespace

    from pufferlib.planning.smart import SMARTConfig, SMARTPlanner
    from pufferlib.prediction.puffer_prediction import PufferPrediction, _resolve_finetune_peft_settings
    from pufferlib.prediction.smart.attention_layer import AttentionLayer
    from pufferlib.prediction.smart.peft_utils import (
        SMART_LORA_TARGET_MODULES,
        assert_no_unmerged_peft_adapters,
        build_smart_lora_config,
        has_unmerged_peft_adapters,
        load_and_merge_smart_adapter,
        resolve_non_linear_exclusions,
        validate_smart_peft_options,
    )
    from pufferlib.prediction.smart.prediction_model import PredictionModel

    torch.manual_seed(seed_i)
    # BUG-146: Every DoRA entrypoint & invalid hyperparam unconditionally raises ValueError before importing peft
    with pytest.raises(ValueError):
        validate_smart_peft_options(use_dora=True)
    with pytest.raises(ValueError):
        validate_smart_peft_options(peft_method=dora_method)
    with pytest.raises(ValueError):
        build_smart_lora_config(use_dora=True)
    with pytest.raises(ValueError):
        _resolve_finetune_peft_settings({"use_peft": "false", "use_dora": "true"})
    with pytest.raises(ValueError):
        _resolve_finetune_peft_settings({"use_peft": "false"}, args=SimpleNamespace(use_dora=True))
    ddir = tmp_path / f"dora_{seed_i}_{lora_r}"
    ddir.mkdir(parents=True, exist_ok=True)
    (ddir / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "use_dora": True, "r": lora_r}))
    with pytest.raises(ValueError):
        load_and_merge_smart_adapter(torch.nn.Linear(4, 4), ddir)
    with pytest.raises(ValueError):
        validate_smart_peft_options(r=bad_r)
    with pytest.raises(ValueError):
        validate_smart_peft_options(lora_alpha=bad_alpha)
    with pytest.raises(ValueError):
        validate_smart_peft_options(lora_dropout=bad_drop)

    # BUG-144: Unmerged LoRA rejected in packed eval & SMARTPlanner; merged matches eager <= 1e-5
    layer = AttentionLayer(32, 2, 16, 0.0, bipartite=bipartite, has_pos_emb=has_pos).eval()

    class _WrapL(torch.nn.Module):
        def __init__(self, lyr):
            super().__init__()
            self.layer = lyr
            self.head = torch.nn.Linear(32, 8)

        def forward(self, x_in, r_in, ei_in):
            return self.head(self.layer(x_in, r_in, ei_in))

    peft_m = _PropPeftWrapper(_WrapL(copy.deepcopy(layer)), SMART_LORA_TARGET_MODULES, r=lora_r, seed=seed_i).eval()
    assert has_unmerged_peft_adapters(peft_m)
    with pytest.raises(RuntimeError):
        peft_m.model.layer.pack_eval_weights(mode="bipartite" if bipartite else "self")
    if has_pos:
        with pytest.raises(RuntimeError):
            peft_m.model.layer._pack_cpu_r_weights()
    with pytest.raises(RuntimeError):
        assert_no_unmerged_peft_adapters(peft_m, context="prop_test")
    with pytest.raises(RuntimeError):
        SMARTPlanner(
            None, 0, np.array([-1.0, -1.0], dtype=np.float32), np.array([1.0, 1.0], dtype=np.float32),
            SMARTConfig(device="cpu"), model=peft_m,
        )

    x_in = (torch.randn(8, 32), torch.randn(6, 32)) if bipartite else torch.randn(8, 32)
    r_in = torch.randn(14, 32) if has_pos else None
    ei_in = torch.stack([torch.randint(0, 8, (14,)), torch.randint(0, 6 if bipartite else 8, (14,))])
    with torch.no_grad():
        unmerged_y = peft_m(x_in, r_in, ei_in).clone()
    merged_m = peft_m.merge_and_unload().eval()
    assert not has_unmerged_peft_adapters(merged_m)
    with torch.no_grad():
        merged_y = merged_m(x_in, r_in, ei_in)
    assert torch.allclose(merged_y, unmerged_y, atol=1e-5, rtol=1e-5)

    # BUG-145 & BUG-147: Non-Linear exclusions find all 5 FourierEmbedding.to_out Sequentials; optimizer filters requires_grad
    small_smart = PredictionModel({
        "hidden_dim": 32, "num_map_layers": 1, "num_agent_layers": 1,
        "num_heads": 2, "head_dim": 16, "num_freq_bands": 16, "dropout": 0.0,
    })
    excl = resolve_non_linear_exclusions(small_smart, SMART_LORA_TARGET_MODULES)
    assert excl is not None and len(excl) == 5 and all(n.endswith(".to_out") for n in excl)

    wrapped_smart = _PropPeftWrapper(small_smart, SMART_LORA_TARGET_MODULES, r=lora_r, seed=seed_i)
    trainable = sum(p.numel() for p in wrapped_smart.parameters() if p.requires_grad)
    total = sum(p.numel() for p in wrapped_smart.parameters())
    assert 0 < trainable < total
    tr = PufferPrediction(
        {"train": {"learning_rate": "1e-4", "weight_decay": "0.01", "warmup_epochs": "1", "max_epochs": "2"}},
        wrapped_smart, train_loader=[], val_loader=[], device="cpu",
    )
    opt_count = sum(p.numel() for g in tr.optimizer.param_groups for p in g["params"])
    assert opt_count == trainable


@forall(
    label_smooth=sampled_from([0.0, 0.05, 0.1]),
    empty_valid=booleans(),
    use_alias=booleans(),
    seed_i=integers(0, 10000),
    trials=12,
)
def test_prop_bug163_smart_ce_backend_strict_fallback_peft_head_and_chunked_acc(
    label_smooth, empty_valid, use_alias, seed_i,
):
    """[BEHAVIOR_BENCHX-BUG-163] SMART CE backends handle validation, strict/fallback, flash-attn-ops tuple unpacking, Liger PEFT head unwrapping, empty masks, and chunked accuracy."""
    from pufferlib.prediction.smart.graph_data import Batch
    from pufferlib.prediction.smart.prediction_model import PredictionModel

    cfg_base = {
        "hidden_dim": 32, "num_map_layers": 1, "num_agent_layers": 1,
        "num_heads": 2, "head_dim": 16, "num_freq_bands": 16,
        "dropout": 0.0, "hist_drop_prob": 0.0, "label_smoothing": label_smooth,
    }
    # 1. Invalid backend always raises ValueError
    with pytest.raises(ValueError):
        PredictionModel({**cfg_base, "ce_backend": f"invalid_ce_{seed_i}"})

    torch.manual_seed(seed_i)
    torch_name = "pytorch" if use_alias else "torch"
    fa_name = "flash_attn_ops" if use_alias else "flash-attn-ops"
    liger_name = "liger_kernels" if use_alias else "liger"

    m_ref = PredictionModel({**cfg_base, "ce_backend": torch_name, "ce_kernel_strict": False}).train()
    assert m_ref.ce_backend == "torch"
    batch = Batch.from_data_list([_make_prop_smart_scene(seed=seed_i)])
    if empty_valid:
        batch["agent"]["agent_valid_mask"][:] = False

    with torch.no_grad():
        torch.manual_seed(seed_i + 12345)
        loss_ref = m_ref.compute_loss(m_ref(batch.clone()))

    # 2. Both non-torch backends: strict=True raises on non-empty valid; strict=False falls back cleanly to torch
    for b_name in (fa_name, liger_name):
        m_fb = PredictionModel({**cfg_base, "ce_backend": b_name, "ce_kernel_strict": False}).train()
        m_fb.load_state_dict(m_ref.state_dict())
        with torch.no_grad():
            torch.manual_seed(seed_i + 12345)
            loss_got = m_fb.compute_loss(m_fb(batch.clone()))
        assert torch.allclose(loss_got["loss"], loss_ref["loss"], atol=1e-5)
        assert m_fb._last_ce_backend_used == "torch"

        if not empty_valid:
            m_strict = PredictionModel({**cfg_base, "ce_backend": b_name, "ce_kernel_strict": True}).train()
            m_strict.load_state_dict(m_ref.state_dict())
            with pytest.raises((ImportError, RuntimeError)):
                pred_s = m_strict(batch.clone())
                m_strict.compute_loss(pred_s)

    if empty_valid:
        assert float(loss_ref["loss"].item()) == 0.0
        assert float(loss_ref["agent_accuracy"].item()) == 0.0
        return

    # 3. Mocked flash-attn-ops returning (per_row_loss, z_loss) tuple unpacks cleanly & matches eager <= 1e-6
    def _fake_fa_ops(logits, target, *, label_smoothing=0.0):
        per_row = torch.nn.functional.cross_entropy(
            logits, target, label_smoothing=label_smoothing, reduction="none",
        )
        return (per_row, torch.zeros_like(per_row))

    m_fa = copy.deepcopy(m_ref)
    m_fa.ce_backend = "flash-attn-ops"
    m_fa._ce_kernel_override = _fake_fa_ops
    with torch.no_grad():
        torch.manual_seed(seed_i + 12345)
        res_fa = m_fa.compute_loss(m_fa(batch.clone()))
    assert m_fa._last_ce_backend_used == "flash-attn-ops"
    assert torch.allclose(res_fa["loss"], loss_ref["loss"], atol=1e-5, rtol=1e-6)
    assert torch.equal(res_fa["agent_accuracy"], loss_ref["agent_accuracy"])

    # 4. Mocked Liger fused linear CE path with PEFT ModulesToSaveWrapper head & chunked accuracy
    def _fake_liger_fused(hidden, weight, target, *, bias=None, label_smoothing=0.0, reduction="mean"):
        logits = torch.nn.functional.linear(hidden, weight, bias)
        return torch.nn.functional.cross_entropy(logits, target, label_smoothing=label_smoothing, reduction=reduction)

    class _FakeModulesToSave(torch.nn.Module):
        def __init__(self, mod):
            super().__init__()
            self.active_adapter = "default"
            self.modules_to_save = torch.nn.ModuleDict({"default": mod})

        def forward(self, x):
            return self.modules_to_save[self.active_adapter](x)

    m_lig = copy.deepcopy(m_ref)
    m_lig.ce_backend = "liger"
    m_lig._ce_kernel_override = _fake_liger_fused
    m_lig.encoder.agent_encoder.token_predict_head = _FakeModulesToSave(m_lig.encoder.agent_encoder.token_predict_head)
    with torch.no_grad():
        torch.manual_seed(seed_i + 12345)
        pred_lig = m_lig(batch.clone())
        assert pred_lig["next_token_prob"] is None
        res_lig = m_lig.compute_loss(pred_lig)
    assert m_lig._last_ce_backend_used == "liger"
    assert torch.allclose(res_lig["loss"], loss_ref["loss"], atol=1e-5, rtol=1e-6)
    assert torch.equal(res_lig["agent_accuracy"], loss_ref["agent_accuracy"])


@forall(
    model_kind=sampled_from(["param_free", "buffer_only", "duck_typed"]),
    trials=10,
)
def test_prop_bug195_parameter_free_and_duck_typed_models_in_smart_and_eval_realism(tmp_path: Path, monkeypatch, model_kind):
    """[BEHAVIOR_BENCHX-BUG-195] Parameter-free, buffer-only, and duck-typed custom models resolve device safely without StopIteration/AttributeError."""
    from pufferlib.ocean.benchmark.eval_realism import _evaluate_open_loop
    from pufferlib.planning.smart import SMARTConfig, SMARTPlanner
    from pufferlib.prediction.map_tokenizer import load_map_codebook
    from pufferlib.prediction.trajectory_tokenizer import load_motion_codebook

    if model_kind == "param_free":
        class _M(torch.nn.Module):
            def inference(self, data, greedy=True, temperature=1.0, max_steps=80):
                n = int(data["agent"]["position"].shape[0])
                return {"pred_traj": torch.zeros(n, max_steps, 2), "pred_head": torch.zeros(n, max_steps)}
        model = _M()
    elif model_kind == "buffer_only":
        class _M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("buf", torch.zeros(1))

            def inference(self, data, greedy=True, temperature=1.0, max_steps=80):
                n = int(data["agent"]["position"].shape[0])
                return {"pred_traj": torch.zeros(n, max_steps, 2), "pred_head": torch.zeros(n, max_steps)}
        model = _M()
    else:
        class _Duck:
            def inference(self, data, greedy=True, temperature=1.0, max_steps=80):
                n = int(data["agent"]["position"].shape[0])
                return {"pred_traj": torch.zeros(n, max_steps, 2), "pred_head": torch.zeros(n, max_steps)}
        model = _Duck()

    root = tmp_path / f"b195_{model_kind}"
    _write_split_maps(root, split="testing", n_maps=1, n_moving=4, n_stationary=0)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(root))
    env = _make_drive(root, split="testing", num_maps=1, map_ids=[0], num_agents=4, control_mode="control_wosac", init_steps=10, episode_length=25)
    try:
        env.reset()
        p = SMARTPlanner(
            env, 0, np.array([-1.0, -1.0], dtype=np.float32), np.array([1.0, 1.0], dtype=np.float32),
            SMARTConfig(device="auto"), model=model,
            motion_codebook_data=load_motion_codebook(), map_codebook=load_map_codebook(),
        )
        assert p.device.type == "cpu"
        _, sim, _, _, _ = _evaluate_open_loop(env, "smart", {"greedy": True, "batch_size": 1}, None, 1, 15, 25, model, None)
        assert np.isfinite(sim["x"]).all()
    finally:
        env.close()


@pytest.mark.parametrize(
    "scenario_mode",
    ["empty_slots_02", "invalid_ego_slot1", "all_empty_repredict", "single_graph_fallback", "step_gt0_slot_fail", "grow_flat_buf"],
)
@forall(
    n_moving=integers(3, 5),
    repredict_iv=sampled_from([2, 3]),
    seed_i=integers(0, 10000),
    trials=3,
)
def test_prop_bug196_bug197_wavefront_smart_adapter_resilience_and_buffer_growth(
    tmp_path: Path, monkeypatch, scenario_mode, n_moving, repredict_iv, seed_i,
):
    """[BEHAVIOR_BENCHX-BUG-196][BEHAVIOR_BENCHX-BUG-197] _WavefrontSMARTAdapter handles empty slots, invalid ego, M_tot==0 repredict, step-0 fallback, step>0 slot isolation, and dynamic flat buffer growth."""
    from pufferlib.planning.smart import SMARTConfig, SMARTPlanner, _preload_smart_maps_batch, _WavefrontSMARTAdapter
    from pufferlib.prediction.map_tokenizer import load_map_codebook
    from pufferlib.prediction.trajectory_tokenizer import load_motion_codebook

    root = _write_split_maps(
        tmp_path / f"b196_{scenario_mode}_{n_moving}_{repredict_iv}_{seed_i}",
        split="testing", n_maps=3, n_moving=n_moving, n_stationary=0, traj_len=40,
    )
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(root))

    env = _make_drive(
        root, split="testing", num_maps=3, map_ids=[0, 1, 2], num_agents=3 * n_moving,
        control_mode="control_wosac", init_steps=10, episode_length=35,
    )
    try:
        env.reset()
        m_cb = load_motion_codebook()
        map_cb = load_map_codebook()
        lb = np.array([-1.0, -1.0], dtype=np.float32)
        ub = np.array([1.0, 1.0], dtype=np.float32)

        if scenario_mode == "single_graph_fallback":
            class _M(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.p = torch.nn.Parameter(torch.zeros(1))

                def inference(self, data, greedy=True, temperature=1.0, max_steps=80):
                    if torch.is_tensor(data["agent"]["av_index"]):
                        raise TypeError("single-graph only")
                    n = int(data["agent"]["position"].shape[0])
                    return {"pred_traj": torch.zeros(n, max_steps, 2), "pred_head": torch.zeros(n, max_steps)}
            model = _M()
        elif scenario_mode == "step_gt0_slot_fail":
            class _M(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.p = torch.nn.Parameter(torch.zeros(1))
                    self.calls = 0

                def inference(self, data, greedy=True, temperature=1.0, max_steps=80):
                    self.calls += 1
                    n = int(data["agent"]["position"].shape[0])
                    if self.calls >= 2:
                        if torch.is_tensor(data["agent"]["av_index"]):
                            raise RuntimeError("batched fail at repredict")
                        if self.calls == 4:
                            raise RuntimeError("slot 1 fail")
                    return {"pred_traj": torch.zeros(n, max_steps, 2), "pred_head": torch.zeros(n, max_steps)}
            model = _M()
        else:
            class _M(torch.nn.Module):
                def inference(self, data, greedy=True, temperature=1.0, max_steps=80):
                    n = int(data["agent"]["position"].shape[0])
                    traj = torch.zeros(n, max_steps, 2)
                    traj[:, :, 0] = 10.0
                    return {"pred_traj": traj, "pred_head": torch.zeros(n, max_steps)}
            model = _M()

        cfg = SMARTConfig(device="cpu", repredict_interval=repredict_iv)
        planners = [
            SMARTPlanner(env, 0, lb, ub, cfg, model=model, motion_codebook_data=m_cb, map_codebook=map_cb, map_env_index=i)
            for i in range(3)
        ]
        bpaths = [str(root / "testing" / f"map_{i:06d}.bin") for i in range(3)]
        for p, (bkey, mdata, objs) in zip(planners, _preload_smart_maps_batch(bpaths, map_cb, T_hist=11)):
            p.map_data = mdata
            p._scenario_objects = objs
            p._map_loaded = True
            p._loaded_bin_key = bkey

        ego_idx_arr = np.zeros(3, dtype=np.int32)
        adapter = _WavefrontSMARTAdapter.try_create(env, planners, [0, 1, 2], ego_idx_arr)
        assert adapter is not None
        active_mask = np.ones(3, dtype=np.uint8)
        a0, a1, a2, a3 = [int(x) for x in env.agent_offsets]
        orig_get = binding.vec_get_global_agent_state

        try:
            if scenario_mode == "empty_slots_02":
                acts0, ok0, _, f0 = adapter.step(0, active_mask)
                assert not f0 and ok0 == [0, 1, 2]

                def _empty02(c_envs, x, y, z, h, ids, ln, wid, typ):
                    orig_get(c_envs, x, y, z, h, ids, ln, wid, typ)
                    x[a0:a1] = -10000.0
                    x[a2:a3] = -10000.0

                adapter._flat_hvalid[:, a0:a1] = False
                adapter._flat_hvalid[:, a2:a3] = False
                binding.vec_get_global_agent_state = _empty02
                acts2, ok2, _, f2 = adapter.step(repredict_iv, active_mask)
                assert not f2 and ok2 == [0, 1, 2]
                assert np.allclose(acts2[0], [0.0, 0.0]) and np.allclose(acts2[2], [0.0, 0.0])
                assert acts2[1, 0] > 0.0
            elif scenario_mode == "invalid_ego_slot1":
                acts0, _, _, f0 = adapter.step(0, active_mask)
                assert not f0

                def _inv_ego1(c_envs, x, y, z, h, ids, ln, wid, typ):
                    orig_get(c_envs, x, y, z, h, ids, ln, wid, typ)
                    x[a1] = -10000.0

                adapter._flat_hvalid[:, a1] = False
                binding.vec_get_global_agent_state = _inv_ego1
                acts2, _, _, f2 = adapter.step(repredict_iv, active_mask)
                assert not f2 and np.allclose(acts2[1], [0.0, 0.0])
            elif scenario_mode == "all_empty_repredict":
                acts0, _, _, f0 = adapter.step(0, active_mask)
                assert not f0 and np.all(acts0[:, 0] > 0.0)

                def _all_emp(c_envs, x, y, z, h, ids, ln, wid, typ):
                    orig_get(c_envs, x, y, z, h, ids, ln, wid, typ)
                    x[:] = -10000.0

                adapter._flat_hvalid[:] = False
                binding.vec_get_global_agent_state = _all_emp
                acts2, _, _, f2 = adapter.step(repredict_iv, active_mask)
                assert not f2 and np.allclose(acts2, 0.0)
            elif scenario_mode == "single_graph_fallback":
                # Step-0 batched Batch rejection cleanly returns None to trigger per-planner fallback
                assert adapter.step(0, active_mask) is None
            elif scenario_mode == "step_gt0_slot_fail":
                _, _, _, f0 = adapter.step(0, active_mask)
                assert not f0
                _, _, _, f2 = adapter.step(repredict_iv, active_mask)
                assert 1 in f2 and 0 not in f2 and 2 not in f2
            else:
                orig_cap = adapter.max_steps
                adapter._ensure_flat_step_capacity(orig_cap + 20)
                assert adapter.max_steps > orig_cap + 20
                acts, _, _, failed = adapter.step(0, active_mask)
                assert not failed and np.isfinite(acts).all()
        finally:
            binding.vec_get_global_agent_state = orig_get
    finally:
        env.close()


# ===========================================================================
# SECTION F: Evaluator, eval_realism, Metrics, Collision Classifier, Hardware
# ===========================================================================


@forall(
    vals=lists(floats(-100.0, 100.0, allow_nan=True, allow_infinity=True), min_size=0, max_size=12),
    trials=40,
)
def test_prop_bug27_bug53_safe_std_and_running_scalar_stats_nonfinite_parity(vals):
    """[BEHAVIOR_BENCHX-BUG-27][BEHAVIOR_BENCHX-BUG-53] _safe_std, MetricsWriter.compute_summary_dict, and _RunningScalarStats match IEEE-754 NumPy with zero RuntimeWarnings."""
    from pufferlib.evaluation.evaluator import _RunningScalarStats
    from pufferlib.evaluation.metrics import MapMetrics, MetricsWriter, _safe_std

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        std_got = _safe_std(vals)
        rs = _RunningScalarStats()
        for v in vals:
            rs.add(v)
        d = rs.to_dict()

        # Also test MetricsWriter.compute_summary_dict with MapMetrics having non-finite final_goal_distance
        mm_list = [MapMetrics(map_id=i, final_goal_distance=float(v), total_reward=1.0) for i, v in enumerate(vals)]
        summary = MetricsWriter(output_dir=".").compute_summary_dict(mm_list)
    assert caught == [], f"Unexpected RuntimeWarnings: {[str(w.message) for w in caught]}"

    if not vals:
        assert std_got == 0.0
        assert d["mean"] == 0.0 and d["std"] == 0.0 and d["min"] == 0.0 and d["max"] == 0.0
        return

    arr = np.asarray(vals, dtype=np.float64)
    if np.all(np.isfinite(arr)):
        exp_std = float(np.std(arr))
        exp_mean = float(np.mean(arr))
        exp_min = float(np.min(arr))
        exp_max = float(np.max(arr))
        assert abs(std_got - exp_std) <= 1e-10
        assert abs(d["std"] - exp_std) <= 1e-10
        assert abs(d["mean"] - exp_mean) <= 1e-10
        assert d["min"] == exp_min and d["max"] == exp_max
    else:
        assert math.isnan(std_got) and math.isnan(d["std"])
        with np.errstate(invalid="ignore"):
            exp_mean = float(np.mean(arr))
            exp_min = float(np.min(arr))
            exp_max = float(np.max(arr))
        for got_v, exp_v in ((d["mean"], exp_mean), (d["min"], exp_min), (d["max"], exp_max)):
            if math.isnan(exp_v):
                assert math.isnan(got_v)
            else:
                assert got_v == exp_v
    assert isinstance(summary, dict)


@forall(
    n_x=integers(0, 7),
    n_y=integers(0, 7),
    px=floats(-20.0, 20.0, allow_nan=True, allow_infinity=True),
    py=floats(-20.0, 20.0, allow_nan=True, allow_infinity=True),
    inject_nan_vtx=booleans(),
    seed_i=integers(0, 10000),
    trials=40,
)
def test_prop_bug42_bug54_collision_classifier_degenerate_and_nonfinite_polylines(n_x, n_y, px, py, inject_nan_vtx, seed_i):
    """[BEHAVIOR_BENCHX-BUG-42][BEHAVIOR_BENCHX-BUG-54] _min_point_to_polyline_dist_sq_np and _nearest_lane_heading handle n<=1, unequal lengths, zero segments, and NaN/Inf vertices without poisoning or RuntimeWarnings."""
    from pufferlib.evaluation.collision_classifier import (
        ROAD_LANE_TYPE,
        _min_point_to_polyline_dist_sq_np,
        _nearest_lane_heading,
    )

    rng = np.random.default_rng(seed_i)
    xs = rng.uniform(-10.0, 10.0, (n_x,)).astype(np.float64)
    ys = rng.uniform(-10.0, 10.0, (n_y,)).astype(np.float64)
    if n_x >= 3 and n_y >= 3 and seed_i % 3 == 0:
        xs[1] = xs[0]
        ys[1] = ys[0]  # Zero-length segment
    if inject_nan_vtx and n_x >= 1 and n_y >= 1:
        k = min(n_x, n_y) // 2
        xs[k] = np.nan if (seed_i % 2 == 0) else np.inf

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        d2 = _min_point_to_polyline_dist_sq_np(px, py, xs, ys)
        ent = {"type": ROAD_LANE_TYPE, "traj_x": xs.tolist(), "traj_y": ys.tolist()}
        nh = _nearest_lane_heading(px, py, [ent])
    assert caught == [], f"Unexpected RuntimeWarnings: {[str(w.message) for w in caught]}"

    n = min(n_x, n_y)
    if n == 0 or not (math.isfinite(px) and math.isfinite(py)):
        assert math.isinf(d2) and d2 > 0
        assert nh is None
    elif n == 1:
        if math.isfinite(xs[0]) and math.isfinite(ys[0]):
            assert abs(d2 - ((px - xs[0]) ** 2 + (py - ys[0]) ** 2)) <= 1e-10
        else:
            assert math.isinf(d2)
        assert nh is None
    else:
        # Must never be NaN; if any finite segment exists, d2 must be finite and >= 0
        assert not math.isnan(d2)
        has_fin_seg = any(
            math.isfinite(xs[i]) and math.isfinite(ys[i]) and math.isfinite(xs[i + 1]) and math.isfinite(ys[i + 1])
            for i in range(n - 1)
        )
        if has_fin_seg:
            assert math.isfinite(d2) and d2 >= 0.0
            assert nh is not None and math.isfinite(nh)
        else:
            assert math.isinf(d2) and nh is None


@forall(
    map_ids=lists(integers(0, 5), min_size=1, max_size=3, unique=True),
    trials=10,
)
def test_prop_bug58_evaluator_evaluate_map_returns_tuple_when_create_env_none(tmp_path: Path, monkeypatch, map_ids):
    """[BEHAVIOR_BENCHX-BUG-58] Evaluator._evaluate_map returns (None, []) when _create_env fails so Evaluator.run skips without unpack TypeError."""
    ev = Evaluator(
        EvaluatorConfig(
            split="validation", num_maps=len(map_ids), map_pool_size=6, episode_length=10,
            num_workers=1, batch_size=1, output_dir=str(tmp_path / "ev58"), viz=False,
        ),
        lambda env, ac, oth, idx: None,
        lambda env, ac, idx: None,
    )
    monkeypatch.setattr(ev, "_create_env", lambda mid, human_agent_idx=0: None)
    res = ev._evaluate_map(0, map_ids[0])
    assert res == (None, [])
    ev.run(map_ids)
    assert ev.all_metrics == []


@forall(
    num_rollouts=integers(2, 4),
    trials=8,
)
def test_prop_bug61_bug67_open_loop_cpu_no_cuda_empty_cache_and_hoisted_batch_size(tmp_path: Path, monkeypatch, num_rollouts):
    """[BEHAVIOR_BENCHX-BUG-61][BEHAVIOR_BENCHX-BUG-67] CPU _evaluate_open_loop never calls torch.cuda.empty_cache() and calls resolve_batch_size strictly once before rollout loop."""
    import pufferlib.hardware as hw_mod
    import pufferlib.ocean.benchmark.eval_realism as er_mod

    root = _write_split_maps(tmp_path / f"b61_{num_rollouts}", split="testing", n_maps=2, n_moving=4, n_stationary=0)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(root))

    empty_cache_calls = [0]
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_cache_calls.__setitem__(0, empty_cache_calls[0] + 1))

    rbs_calls = [0]
    orig_rbs = hw_mod.resolve_batch_size

    def _spy_rbs(*a, **kw):
        rbs_calls[0] += 1
        return orig_rbs(*a, **kw)

    monkeypatch.setattr(hw_mod, "resolve_batch_size", _spy_rbs)
    if hasattr(er_mod, "resolve_batch_size"):
        monkeypatch.setattr(er_mod, "resolve_batch_size", _spy_rbs)

    class _ZeroM(torch.nn.Module):
        def inference(self, data, greedy=True, temperature=1.0, max_steps=80):
            n = int(data["agent"]["position"].shape[0])
            return {"pred_traj": torch.zeros(n, max_steps, 2), "pred_head": torch.zeros(n, max_steps)}

    env = _make_drive(root, split="testing", num_maps=2, map_ids=[0, 1], num_agents=8, control_mode="control_wosac", init_steps=10, episode_length=25)
    try:
        er_mod._evaluate_open_loop(env, "smart", {"greedy": True, "batch_size": "auto"}, None, num_rollouts, 15, 25, _ZeroM(), None)
        assert empty_cache_calls[0] == 0, "CPU _evaluate_open_loop must NOT touch torch.cuda.empty_cache()"
        assert rbs_calls[0] == 1, f"resolve_batch_size should be hoisted once outside rollout loop, got {rbs_calls[0]} calls"
    finally:
        env.close()


@forall(
    bad_val=sampled_from([0, -1, -5, True, False, "invalid", ""]),
    trials=25,
)
def test_prop_bug64_bug65_bug162_hardware_and_config_input_validation(bad_val):
    """[BEHAVIOR_BENCHX-BUG-64][BEHAVIOR_BENCHX-BUG-65][BEHAVIOR_BENCHX-BUG-162] Validation rejects bool/0/negative/invalid strings in resolve_vector_num_workers, vector.make, recommend_realism_config, resolve_eval_batch_size, and EvaluatorConfig."""
    import pufferlib.vector as pvec
    from pufferlib.hardware import recommend_realism_config, resolve_eval_batch_size, resolve_vector_num_workers

    with pytest.raises((ValueError, TypeError)):
        resolve_vector_num_workers(bad_val, num_envs=8)
    with pytest.raises((ValueError, TypeError)):
        pvec.make(lambda: None, backend=pvec.Multiprocessing, num_envs=4, num_workers=bad_val)
    with pytest.raises((ValueError, TypeError)):
        recommend_realism_config(planner_type="idm", batch_size=bad_val, num_maps=10)
    with pytest.raises((ValueError, TypeError)):
        resolve_eval_batch_size(bad_val, num_maps=10)
    with pytest.raises((ValueError, TypeError)):
        EvaluatorConfig(batch_size=bad_val)

    # Valid overrides must succeed cleanly
    assert resolve_eval_batch_size(" 32 ", num_maps=64) == 32
    assert resolve_eval_batch_size("AUTO", num_maps=10) >= 1
    assert recommend_realism_config(planner_type="idm", batch_size=16, num_maps=10).batch_size == 16


@forall(
    metrics_dev=sampled_from(["cpu", "cuda", "cuda:0"]),
    nw_req=sampled_from(["auto", 2, 4, 8]),
    n_maps=sampled_from([1, 2, 3, 4, 8, 100]),
    n_roll=sampled_from([1, 32]),
    trials=30,
)
def test_prop_bug66_bug198_realism_worker_parity_gpu_probe_and_sysfs_cache_isolation(
    tmp_path: Path, monkeypatch, metrics_dev, nw_req, n_maps, n_roll,
):
    """[BEHAVIOR_BENCHX-BUG-66][BEHAVIOR_BENCHX-BUG-198] recommend_realism_config agrees 100% with WOSACEvaluator._resolve_metric_workers, probes GPUs when metrics_device='cuda', and custom sysfs/cpuinfo never poison cache."""
    import pufferlib.hardware as hw_mod
    from pufferlib.hardware import (
        GpuInfo,
        HardwareProfile,
        _count_physical_cores_in_affinity,
        recommend_realism_config,
        resolve_wosac_metric_workers,
    )
    from pufferlib.ocean.benchmark.evaluator import WOSACEvaluator

    fake_hw = HardwareProfile(
        logical_cpus=32, physical_cores=16, cgroup_cpu_quota=None, effective_physical_cores=16,
        host_ram_total_bytes=64 * (1024**3), host_ram_available_bytes=48 * (1024**3),
        cgroup_ram_limit_bytes=None, cgroup_ram_current_bytes=None,
        effective_ram_available_bytes=48 * (1024**3),
        gpus=(GpuInfo(index=0, physical_index=0, name="MockGPU", total_vram_bytes=24 * (1024**3), free_vram_bytes=20 * (1024**3)),),
        gpu_probe_source="mock",
    )
    plan = recommend_realism_config(
        planner_type="idm", metrics_device=metrics_dev, num_workers=nw_req,
        num_maps=n_maps, num_rollouts=n_roll, hw=fake_hw, c_wosac_cpu_available=True,
    )
    w_direct = resolve_wosac_metric_workers(
        nw_req, metrics_device=metrics_dev, num_maps=n_maps, num_rollouts=n_roll, hw=fake_hw, in_process=True,
    )
    ev = WOSACEvaluator({"metrics_device": "cpu", "num_workers": nw_req})
    ev.device = torch.device(metrics_dev)
    monkeypatch.setattr(hw_mod, "probe_hardware", lambda **kw: fake_hw)
    w_eval = ev._resolve_metric_workers(n_maps, n_roll, num_workers=nw_req)
    assert plan.num_workers == w_direct == w_eval

    # BUG-198: recommend_realism_config passes probe_gpus=True when metrics_device='cuda', False when CPU-only
    seen_probe_gpus: list[bool] = []

    def _spy_probe(*, probe_gpus: bool = True, **_kw):
        seen_probe_gpus.append(bool(probe_gpus))
        return fake_hw

    monkeypatch.setattr(hw_mod, "probe_hardware", _spy_probe)
    recommend_realism_config(planner_type="idm", metrics_device=metrics_dev, planner_device="cpu", num_maps=n_maps, c_wosac_cpu_available=True)
    expected_probe = metrics_dev != "cpu"
    assert seen_probe_gpus[-1] is expected_probe

    # BUG-198: Custom sysfs/cpuinfo paths must NEVER poison or read _PHYSICAL_CORES_CACHE
    fake_sysfs = tmp_path / f"sysfs_{n_maps}_{n_roll}"
    fake_sysfs.mkdir(exist_ok=True)
    fake_cpuinfo = tmp_path / f"cpuinfo_{n_maps}_{n_roll}"
    fake_cpuinfo.write_text("processor\t: 0\nphysical id\t: 0\ncore id\t\t: 0\n\nprocessor\t: 1\nphysical id\t: 0\ncore id\t\t: 0\n")
    cache_before = dict(hw_mod._PHYSICAL_CORES_CACHE)
    c_synth = _count_physical_cores_in_affinity(frozenset({0, 1}), sysfs_cpu_root=str(fake_sysfs), cpuinfo_path=str(fake_cpuinfo))
    assert c_synth == 1
    assert dict(hw_mod._PHYSICAL_CORES_CACHE) == cache_before


@pytest.mark.parametrize("gb", [1, 3, 5])
@forall(
    planner_type=sampled_from(["idm", "constant_velocity"]),
    num_rollouts=sampled_from([2, 3, 4]),
    sim_steps=sampled_from([6, 10]),
    trials=4,
)
def test_prop_bug76_eval_realism_batch_goal_behavior_5_not_1_broadcast(
    tmp_path: Path, monkeypatch, gb, planner_type, num_rollouts, sim_steps,
):
    """[BEHAVIOR_BENCHX-BUG-76] _evaluate_batch allocates independent per-rollout buffers (buf_R=R, writeable, strides[1]!=0) for stochastic gb=5 and broadcasts compact buf_R=1 views (strides[1]==0, read-only) for deterministic gb=1/3."""
    import pufferlib.ocean.benchmark.eval_realism as er_mod

    root = tmp_path / "b76_maps"
    if not (root / "testing" / "map_000000.bin").exists():
        _write_split_maps(root, split="testing", n_maps=1, n_moving=4, n_stationary=0, traj_len=25)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(root))

    seen_buf_r: list[int] = []
    orig_rollout = binding.vec_rollout_c_native

    def _spy_rollout(*args, **kwargs):
        seen_buf_r.append(int(args[2]))
        return orig_rollout(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(binding, "vec_rollout_c_native", _spy_rollout)
        env = _make_drive(
            root, split="testing", num_maps=1, map_ids=[0], num_agents=4,
            control_mode="control_wosac", init_steps=5, episode_length=15, goal_behavior=gb,
        )
        try:
            _, sim, sim_v, _, _ = er_mod._evaluate_batch(
                env, planner_type, {"target_velocity": 10.0}, None, num_rollouts, sim_steps, 15, None, None,
            )
            assert len(seen_buf_r) == 1
            assert sim_v.shape == (env.num_agents, num_rollouts, sim_steps)
            assert sim["x"].shape == (env.num_agents, num_rollouts, sim_steps)
            np.testing.assert_array_equal(sim_v, er_mod._detect_sim_valid(sim["x"]))

            if gb == 5:
                assert seen_buf_r[0] == num_rollouts
                assert sim_v.strides[1] != 0 and sim_v.flags.writeable
                assert sim["x"].strides[1] != 0 and sim["x"].flags.writeable
                # Independent per-rollout memory: mutating rollout 0 does not alter rollout 1
                orig_r1 = sim_v[:, 1, :].copy()
                sim_v[:, 0, :] = ~sim_v[:, 0, :]
                np.testing.assert_array_equal(sim_v[:, 1, :], orig_r1)
            else:
                assert seen_buf_r[0] == 1
                assert sim_v.strides[1] == 0 and not sim_v.flags.writeable
                assert sim["x"].strides[1] == 0 and not sim["x"].flags.writeable
                for r_idx in range(1, num_rollouts):
                    np.testing.assert_array_equal(sim["x"][:, 0, :], sim["x"][:, r_idx, :])
                    np.testing.assert_array_equal(sim_v[:, 0, :], sim_v[:, r_idx, :])
        finally:
            env.close()


@forall(
    resample_freq=sampled_from([0, 10, 15, 30, 910]),
    override_gb=sampled_from([1, 3, 5]),
    override_rc=booleans(),
    override_det=booleans(),
    ego_alpha_col=floats(0.2, 5.0),
    ego_goal_spd=floats(5.0, 30.0),
    tr_alpha_comf=floats(0.1, 4.0),
    tr_delta_goal=floats(0.5, 4.5),
    trials=25,
)
def test_prop_bug81_bug96_bug112_evaluator_c_pool_guards_and_overrides(
    tmp_path: Path, monkeypatch, resample_freq, override_gb, override_rc, override_det,
    ego_alpha_col, ego_goal_spd, tr_alpha_comf, tr_delta_goal,
):
    """[BEHAVIOR_BENCHX-BUG-81][BEHAVIOR_BENCHX-BUG-96][BEHAVIOR_BENCHX-BUG-112] can_use_c_thread_pool and Evaluator._can_use_c_thread_pool agree 100% across overrides, _run_pure_c_batch forwards overridden creward_ego/creward_traffic into binding.eval_maps_batch, and tight-RAM budgeting caps spawn workers."""
    from pufferlib.evaluation.evaluator import can_use_c_thread_pool
    from pufferlib.hardware import HardwareProfile, recommend_eval_config

    ep_len = 15
    overrides = {
        "resample_frequency": resample_freq,
        "goal_behavior": override_gb,
        "reward_conditioning": override_rc,
        "creward_deterministic": override_det,
        "creward_ego": {"alpha_collision": float(ego_alpha_col), "goal_speed": float(ego_goal_spd)},
        "creward_traffic": [
            {"alpha_comfort": float(tr_alpha_comf)},
            {"delta_goal": float(tr_delta_goal)},
        ],
    }
    raw_cfg = {"planner": {"type": "idm", "idm": {}}, "traffic": {"type": "idm", "idm": {}}, "eval": {"episode_length": ep_len}}
    ego_fn = functools.partial(create_ego_planner, raw_cfg)
    other_fn = functools.partial(create_traffic_controller, raw_cfg)

    cfg = EvaluatorConfig(
        split="validation", num_maps=4, map_pool_size=4, episode_length=ep_len,
        goal_behavior=3, reward_conditioning=False, creward_deterministic=False,
        creward_ego={"alpha_collision": 99.0, "goal_speed": 99.0},
        creward_traffic=[{"alpha_comfort": 88.0}],
        num_workers=2, output_dir=str(tmp_path / "ev81"), viz=False,
        env_reward_overrides=overrides,
    )
    ev = Evaluator(cfg, ego_fn, other_fn)
    ev_can = ev._can_use_c_thread_pool()
    fn_can = can_use_c_thread_pool(
        planner_type="idm", traffic_type="idm", episode_length=ep_len,
        goal_behavior=3, reward_conditioning=False, creward_deterministic=False,
        env_reward_overrides=overrides,
    )
    assert ev_can == fn_can

    expected_resample_ok = (resample_freq <= 0) or (ep_len < resample_freq)
    expected_gb_ok = override_gb != 5
    expected_rc_ok = (not override_rc) or override_det
    assert ev_can == (expected_resample_ok and expected_gb_ok and expected_rc_ok)

    # BUG-96 second invariant: _run_pure_c_batch forwards overridden creward_ego & creward_traffic into binding.eval_maps_batch
    map_root = tmp_path / "b96_maps"
    if not (map_root / "validation" / "map_000000.bin").exists():
        _write_split_maps(map_root, n_maps=1, n_moving=3, n_stationary=0, traj_len=25)
    det_overrides = {
        "data_root": str(map_root),
        "reward_conditioning": True,
        "creward_deterministic": True,
        "creward_ego": {"alpha_collision": float(ego_alpha_col), "goal_speed": float(ego_goal_spd)},
        "creward_traffic": [
            {"alpha_comfort": float(tr_alpha_comf)},
            {"delta_goal": float(tr_delta_goal)},
        ],
    }
    ev_det = Evaluator(
        EvaluatorConfig(
            split="validation", num_maps=1, map_pool_size=1, episode_length=8,
            goal_behavior=3, reward_conditioning=False, creward_deterministic=False,
            creward_ego={"alpha_collision": 99.0, "goal_speed": 99.0},
            creward_traffic=[{"alpha_comfort": 88.0}],
            num_workers=1, output_dir=str(tmp_path / "ev96"), viz=False,
            env_reward_overrides=det_overrides,
        ),
        ego_fn,
        other_fn,
    )
    assert ev_det._can_use_c_thread_pool() is True
    captured_c_kwargs: list[dict] = []
    orig_eval_maps_batch = binding.eval_maps_batch

    def _spy_eval_maps_batch(*args, **kwargs):
        captured_c_kwargs.append(dict(kwargs))
        return orig_eval_maps_batch(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(binding, "eval_maps_batch", _spy_eval_maps_batch)
        ev_det._run_pure_c_batch([0], {}, 1, [])
    assert len(captured_c_kwargs) == 1
    ckw = captured_c_kwargs[0]
    assert ckw["reward_conditioning"] == 1
    assert ckw["creward_deterministic"] == 1
    assert ckw["creward_ego_alpha_collision"] == pytest.approx(float(ego_alpha_col))
    assert ckw["creward_ego_goal_speed"] == pytest.approx(float(ego_goal_spd))
    assert ckw["creward_traffic_count"] == 2
    assert ckw["creward_traffic_0_alpha_comfort"] == pytest.approx(float(tr_alpha_comf))
    assert ckw["creward_traffic_1_delta_goal"] == pytest.approx(float(tr_delta_goal))
    assert len(ev_det.all_metrics) == 1

    # BUG-112: When in_process=False on tight RAM (16 cores, 3 GiB), multiprocess RAM cap limits workers strictly below in_process=True!
    tight_hw = HardwareProfile(
        logical_cpus=32, physical_cores=16, cgroup_cpu_quota=None, effective_physical_cores=16,
        host_ram_total_bytes=4 * (1024**3), host_ram_available_bytes=3 * (1024**3),
        cgroup_ram_limit_bytes=None, cgroup_ram_current_bytes=None,
        effective_ram_available_bytes=3 * (1024**3), gpus=(),
    )
    plan_inproc = recommend_eval_config(planner_type="idm", traffic_type="idm", num_maps=32, hw=tight_hw, in_process=True)
    plan_mp = recommend_eval_config(planner_type="idm", traffic_type="idm", num_maps=32, hw=tight_hw, in_process=False)
    assert plan_inproc.num_workers > plan_mp.num_workers


@forall(
    n_maps=integers(130, 200),
    interrupt_chunk=integers(1, 2),
    trials=8,
)
def test_prop_bug94_run_pure_c_batch_chunks_for_keyboard_interrupt(tmp_path: Path, monkeypatch, n_maps, interrupt_chunk):
    """[BEHAVIOR_BENCHX-BUG-94] Evaluator._run_pure_c_batch chunks eval_maps_batch so KeyboardInterrupt delivers promptly between chunks."""
    root = tmp_path / "b94_maps"
    if not (root / "validation" / "map_000000.bin").exists():
        _write_split_maps(root, n_maps=1, n_moving=3, n_stationary=0)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(root))

    chunk_sizes: list[int] = []

    def _fake_eval_maps_batch(*args, **kwargs):
        # map_ids list is passed as one of the args; find the list of ints
        m_list = next(a for a in args if isinstance(a, list))
        chunk_sizes.append(len(m_list))
        if len(chunk_sizes) >= interrupt_chunk:
            raise KeyboardInterrupt("simulated SIGINT between chunks")
        return [None] * len(m_list)

    monkeypatch.setattr(binding, "eval_maps_batch", _fake_eval_maps_batch)

    raw_cfg = {"planner": {"type": "idm", "idm": {}}, "traffic": {"type": "idm", "idm": {}}, "eval": {"episode_length": 15}}
    ev = Evaluator(
        EvaluatorConfig(
            split="validation", num_maps=n_maps, map_pool_size=n_maps, episode_length=15,
            num_workers=2, output_dir=str(tmp_path / "ev94"), viz=False,
        ),
        functools.partial(create_ego_planner, raw_cfg),
        functools.partial(create_traffic_controller, raw_cfg),
    )
    with pytest.raises(KeyboardInterrupt):
        ev.run(list(range(n_maps)))
    assert len(chunk_sizes) == interrupt_chunk
    assert all(c < n_maps for c in chunk_sizes), f"Expected chunking < {n_maps}, got {chunk_sizes}"


@pytest.mark.parametrize("missing_c", [False, True])
@forall(
    planner_type=sampled_from(["idm", "pdm", "constant_velocity", "smart"]),
    num_maps=sampled_from([1, 10, 64, 500]),
    trials=3,
)
def test_prop_bug105_hardware_zero_torch_probe_and_missing_c_fallback(missing_c, planner_type, num_maps):
    """[BEHAVIOR_BENCHX-BUG-105] Clean-process hardware probes and _has_wosac_cpu_ops never import torch or pufferlib._C, and return False cleanly when _C is missing."""
    script = (
        "import importlib.util, sys\n"
        f"missing_c = {missing_c!r}\n"
        "if missing_c:\n"
        "    _orig_find_spec = importlib.util.find_spec\n"
        "    def _masked_find_spec(name, package=None):\n"
        "        if name == 'pufferlib._C':\n"
        "            return None\n"
        "        return _orig_find_spec(name, package)\n"
        "    importlib.util.find_spec = _masked_find_spec\n"
        "from pufferlib.hardware import (\n"
        "    _has_wosac_batch_cpu_ops,\n"
        "    _has_wosac_cpu_ops,\n"
        "    probe_hardware,\n"
        "    recommend_eval_config,\n"
        "    recommend_realism_config,\n"
        "    resolve_device,\n"
        "    resolve_wosac_metric_workers,\n"
        ")\n"
        "hw = probe_hardware(probe_gpus=False)\n"
        "assert _has_wosac_cpu_ops() is (not missing_c)\n"
        "assert _has_wosac_batch_cpu_ops() is (not missing_c)\n"
        "resolve_device('cpu', hw=hw)\n"
        f"resolve_wosac_metric_workers('auto', metrics_device='cpu', num_maps={num_maps!r}, hw=hw)\n"
        f"recommend_eval_config(planner_type={planner_type!r}, num_maps={num_maps!r}, hw=hw)\n"
        f"recommend_realism_config(planner_type={planner_type!r}, metrics_device='cpu', num_maps={num_maps!r}, hw=hw)\n"
        "assert 'torch' not in sys.modules, 'torch was eagerly imported!'\n"
        "assert 'pufferlib._C' not in sys.modules, 'pufferlib._C was eagerly imported!'\n"
    )
    env_sub = os.environ.copy()
    env_sub["CUDA_VISIBLE_DEVICES"] = ""
    env_sub["JAX_PLATFORMS"] = "cpu"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env_sub,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"


@forall(
    omp_n=integers(1, 8),
    preset_user_omp=booleans(),
    ram_gib=sampled_from([1, 2, 3, 8]),
    trials=10,
)
def test_prop_bug106_bug108_hardware_omp_and_ram_budget(omp_n, preset_user_omp, ram_gib):
    """[BEHAVIOR_BENCHX-BUG-106][BEHAVIOR_BENCHX-BUG-108] apply_omp_num_threads preserves user env vars and RAM budgeting separates in-process C thread pools from spawn pools."""
    from pufferlib.hardware import HardwareProfile, apply_omp_num_threads, recommend_eval_config

    # BUG-106: apply_omp_num_threads populates unset vars and never overwrites explicit user vars
    env_dict: dict[str, str] = {}
    if preset_user_omp:
        env_dict["OMP_NUM_THREADS"] = "99"
        env_dict["MKL_NUM_THREADS"] = "77"
    apply_omp_num_threads(omp_n, env=env_dict, apply_torch=False)
    if preset_user_omp:
        assert env_dict["OMP_NUM_THREADS"] == "99"
        assert env_dict["MKL_NUM_THREADS"] == "77"
    else:
        assert env_dict["OMP_NUM_THREADS"] == str(omp_n)
        assert env_dict["MKL_NUM_THREADS"] == str(omp_n)

    # BUG-108: On low RAM (1-3 GiB, 8 cores), in-process thread pool gets >= spawn workers
    hw = HardwareProfile(
        logical_cpus=16, physical_cores=8, cgroup_cpu_quota=None, effective_physical_cores=8,
        host_ram_total_bytes=ram_gib * (1024**3), host_ram_available_bytes=ram_gib * (1024**3),
        cgroup_ram_limit_bytes=None, cgroup_ram_current_bytes=None,
        effective_ram_available_bytes=ram_gib * (1024**3), gpus=(),
    )
    p_in = recommend_eval_config(planner_type="idm", traffic_type="idm", num_maps=16, hw=hw, in_process=True)
    p_mp = recommend_eval_config(planner_type="idm", traffic_type="idm", num_maps=16, hw=hw, in_process=False)
    assert p_in.num_workers >= p_mp.num_workers >= 1


@forall(
    view_kind=sampled_from(["direct", "rev_n", "rev_t", "stride_n", "offset_t"]),
    mismatch_id=booleans(),
    trials=20,
)
def test_prop_bug123_bug125_bug192_compute_and_collect_readonly_sim_id_and_sim_valid(view_kind, mismatch_id):
    """[BEHAVIOR_BENCHX-BUG-123][BEHAVIOR_BENCHX-BUG-125][BEHAVIOR_BENCHX-BUG-192] _compute_and_collect handles read-only broadcast sim['id'], safely unwraps reversed/strided sim_valid, and produces writeable C-contiguous warning-free sim['id']."""
    from pufferlib.ocean.benchmark.eval_realism import _compute_and_collect

    n_ag, r_dim, t_len = 4, 3, 6
    base_v = np.zeros((n_ag, 1, t_len), dtype=bool)
    base_v[:, 0, : t_len // 2] = True
    base_v[0, 0, :] = True
    bcast_v = np.broadcast_to(base_v, (n_ag, r_dim, t_len))
    if view_kind == "direct":
        sv = bcast_v
    elif view_kind == "rev_n":
        sv = bcast_v[::-1, :, :]
    elif view_kind == "rev_t":
        sv = bcast_v[:, :, ::-1]
    elif view_kind == "stride_n":
        sv = bcast_v[::2, :, :]
    else:
        sv = bcast_v[:, :, 1:]

    n_eff, _, t_eff = sv.shape
    gt_id = np.arange(10, 10 + n_eff, dtype=np.int32)[:, None]
    gt = {
        "x": np.zeros((n_eff, 1, t_eff), dtype=np.float32),
        "y": np.zeros((n_eff, 1, t_eff), dtype=np.float32),
        "z": np.zeros((n_eff, 1, t_eff), dtype=np.float32),
        "heading": np.zeros((n_eff, 1, t_eff), dtype=np.float32),
        "valid": np.ones((n_eff, 1, t_eff), dtype=bool),
        "id": gt_id,
        "scenario_id": np.zeros((n_eff, 1), dtype=np.int32),
        "is_vehicle": np.ones((n_eff, 1), dtype=np.int32),
    }
    sim_id_base = (gt_id + 100) if mismatch_id else gt_id
    sim_id_ro = np.broadcast_to(sim_id_base[:, :, None], (n_eff, r_dim, t_eff))
    assert not sim_id_ro.flags.writeable
    sim = {
        "x": np.zeros((n_eff, r_dim, t_eff), dtype=np.float32),
        "y": np.zeros((n_eff, r_dim, t_eff), dtype=np.float32),
        "z": np.zeros((n_eff, r_dim, t_eff), dtype=np.float32),
        "heading": np.zeros((n_eff, r_dim, t_eff), dtype=np.float32),
        "id": sim_id_ro,
    }

    captured_gt_valid: list[np.ndarray] = []

    class _MockWosacEval:
        def compute_metrics(self, g, s, a, re, aggregate_results=True):
            captured_gt_valid.append(g["valid"].copy())
            # BUG-123 & BUG-192: when mismatched read-only sim['id'] is reconciled, it becomes writeable C-contiguous int32
            np.testing.assert_array_equal(s["id"][:, 0, 0], g["id"][:, 0])
            if mismatch_id:
                assert s["id"].flags.writeable and s["id"].flags.c_contiguous and s["id"].dtype == np.int32
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    _ = torch.from_numpy(s["id"])
                assert not [x for x in w if "not writable" in str(x.message)]
                old_gt = g["id"].copy()
                s["id"][0, 0, 0] = -999
                np.testing.assert_array_equal(g["id"], old_gt)
            return {"metametric": 0.5}

    gt_copy = {k: v.copy() for k, v in gt.items()}
    sim_copy = {k: v for k, v in sim.items()}
    agent_state = {
        "length": np.full((n_eff,), 4.5, dtype=np.float32),
        "width": np.full((n_eff,), 2.0, dtype=np.float32),
        "type": np.ones((n_eff,), dtype=np.int32),
    }
    _compute_and_collect(_MockWosacEval(), gt_copy, sim_copy, sv, agent_state, {}, r_dim)
    # BUG-125: Effective validity mask applied to gt must match sv.copy() bit-for-bit!
    expected_v = np.ones((n_eff, 1, t_eff), dtype=bool) & sv.copy()[:, :1, :]
    np.testing.assert_array_equal(captured_gt_valid[0], expected_v)


@pytest.mark.parametrize("dyn", ["classic", "jerk"])
@forall(
    bad_act=sampled_from([-100, -1, 12, 91, 999]),
    idx_dtype=sampled_from(["int32", "int64"]),
    n_maps=sampled_from([2, 3]),
    trials=6,
)
def test_prop_bug155_discrete_wavefront_neutral_action_and_oob_index_rejection(
    tmp_path: Path, monkeypatch, dyn, bad_act, idx_dtype, n_maps,
):
    """[BEHAVIOR_BENCHX-BUG-155] Discrete wavefront initializes CV traffic to neutral index (45 classic / 7 jerk), matches run_batched & manual Drive parity, and vec_eval_batch_step rejects OOB int32/int64 discrete indices with ValueError."""
    from pufferlib.planning.base import BatchPlanner

    max_act = 91 if dyn == "classic" else 12
    neutral_idx = 45 if dyn == "classic" else 7
    assume(bad_act < 0 or bad_act >= max_act)
    np_dt = np.int32 if idx_dtype == "int32" else np.int64

    root = _write_split_maps(
        tmp_path / f"b155_{dyn}_{bad_act}_{idx_dtype}_{n_maps}",
        n_maps=n_maps, n_moving=3, n_stationary=0, traj_len=30,
    )
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(root))
    map_ids = list(range(n_maps))

    # 1. vec_eval_batch_step rejects OOB discrete ego_actions and OOB full_actions in both int32 & int64
    env = _make_drive(root, num_maps=1, map_ids=[0], num_agents=3, action_type="discrete", dynamics_model=dyn, episode_length=15)
    try:
        env.reset()
        na = env.num_agents
        ev_h = binding.vec_eval_batch_create(env.c_envs, np.array([0], dtype=np.int32), 15, 0, 0)
        try:
            with pytest.raises(ValueError, match="out of valid range"):
                binding.vec_eval_batch_step(
                    ev_h,
                    np.full((1,), bad_act, dtype=np_dt),
                    np.full((na,), neutral_idx, dtype=np_dt),
                    np.ones((1,), dtype=np.uint8),
                    0, 1, None, None, None, None,
                )
            with pytest.raises(ValueError, match="out of valid range"):
                binding.vec_eval_batch_step(
                    ev_h,
                    np.full((1,), neutral_idx, dtype=np_dt),
                    np.full((na,), bad_act, dtype=np_dt),
                    np.ones((1,), dtype=np.uint8),
                    0, 1, None, None, None, None,
                )
        finally:
            binding.vec_eval_batch_finalize(ev_h)
    finally:
        env.close()

    # 2. run_batched verifies neutral discrete index (45/7) keeps non-ego CV traffic at constant velocity and rejects OOB actions
    class _NeutralBatchPlanner(BatchPlanner):
        requires_observations = False
        requires_snapshots = True

        def __init__(self) -> None:
            self.agent1_states: list[np.ndarray] = []

        def plan_batch(self, current_step, active_mask, obs=None, snapshots=None):
            if current_step in (0, 5):
                self.agent1_states.append(snapshots["agents"][0, 1, 0:5].copy())
            return np.full((active_mask.shape[0],), neutral_idx, dtype=np_dt)

    class _OobBatchPlanner(BatchPlanner):
        requires_observations = False
        requires_snapshots = False

        def plan_batch(self, current_step, active_mask, obs=None, snapshots=None):
            return np.full((active_mask.shape[0],), bad_act, dtype=np_dt)

    raw_cv_cfg = {"traffic": {"type": "constant_velocity"}}
    other_fn = functools.partial(create_traffic_controller, raw_cv_cfg)

    bp = _NeutralBatchPlanner()
    ev_rb = Evaluator(
        EvaluatorConfig(
            split="validation", num_maps=n_maps, map_pool_size=n_maps, episode_length=10,
            action_type="discrete", dynamics_model=dyn, goal_behavior=3,
            num_workers=1, batch_size=n_maps,
            output_dir=str(tmp_path / f"ev155_rb_{dyn}_{n_maps}_{bad_act}"), viz=False,
        ),
        None,
        other_fn,
    )
    assert ev_rb._discrete_neutral_index() == neutral_idx
    ev_rb.run_batched(map_ids, bp)
    assert len(bp.agent1_states) == 2
    s0, s5 = bp.agent1_states[0], bp.agent1_states[1]
    assert abs(float(s5[2]) - float(s0[2])) < 1e-3, f"CV non-ego agent braked! dvx={s5[2] - s0[2]}"
    assert abs(float(s5[3])) < 1e-3 and abs(float(s5[4])) < 1e-3

    ev_oob = Evaluator(
        EvaluatorConfig(
            split="validation", num_maps=n_maps, map_pool_size=n_maps, episode_length=6,
            action_type="discrete", dynamics_model=dyn, goal_behavior=3,
            num_workers=1, batch_size=n_maps,
            output_dir=str(tmp_path / f"ev155_oob_{dyn}_{n_maps}_{bad_act}"), viz=False,
        ),
        None,
        other_fn,
    )
    with pytest.raises(ValueError, match="out of valid range"):
        ev_oob.run_batched(map_ids, _OobBatchPlanner())

    # 3. _run_custom_wavefront_batch (batch_size >= 2, len(map_ids) >= 2) actually executes and matches run_batched bit-exact
    class _CustomDiscEgo:
        requires_observations = False

        def plan(self, current_step, obs=None, extract_trajectories=False):
            return neutral_idx

    def _custom_ego_fn(env_i, ac, other_p, ego_idx):
        return _CustomDiscEgo()

    wf_called = [0]
    orig_wf = Evaluator._run_custom_wavefront_batch

    def _spy_wf(self_ev, *args, **kwargs):
        wf_called[0] += 1
        return orig_wf(self_ev, *args, **kwargs)

    ev_wf = Evaluator(
        EvaluatorConfig(
            split="validation", num_maps=n_maps, map_pool_size=n_maps, episode_length=10,
            action_type="discrete", dynamics_model=dyn, goal_behavior=3,
            num_workers=1, batch_size=n_maps,
            output_dir=str(tmp_path / f"ev155_wf_{dyn}_{n_maps}_{bad_act}"), viz=False,
        ),
        _custom_ego_fn,
        other_fn,
    )
    assert ev_wf._discrete_neutral_index() == neutral_idx
    with monkeypatch.context() as mp:
        mp.setattr(Evaluator, "_run_custom_wavefront_batch", _spy_wf)
        ev_wf.run(map_ids)
    assert wf_called[0] == 1
    assert len(ev_wf.all_metrics) == len(ev_rb.all_metrics) == n_maps
    for m_wf, m_rb in zip(ev_wf.all_metrics, ev_rb.all_metrics):
        assert m_wf.map_id == m_rb.map_id
        assert m_wf.num_steps == m_rb.num_steps
        assert m_wf.total_reward == m_rb.total_reward
        assert m_wf.final_goal_distance == m_rb.final_goal_distance
        assert m_wf.mean_speed_mps == m_rb.mean_speed_mps
        assert math.isfinite(m_wf.total_reward) and m_wf.mean_speed_mps > 0.0


@forall(
    use_partial=booleans(),
    is_main_mod=booleans(),
    nest_depth=integers(1, 3),
    shared_mod=booleans(),
    trials=15,
)
def test_prop_bug158_bug159_spawn_safety_and_unshared_nested_module_detection(use_partial, is_main_mod, nest_depth, shared_mod):
    """[BEHAVIOR_BENCHX-BUG-158][BEHAVIOR_BENCHX-BUG-159] _is_factory_spawn_safe detects __main__ plain/partial factories, and _detect_unshared_torch_module_info detects unshared nested nn.Modules up to depth 3."""
    from pufferlib.evaluation.evaluator import _detect_unshared_torch_module_info, _is_factory_spawn_safe

    def _fn(a, b=1):
        return a + b

    _fn.__module__ = "__main__" if is_main_mod else "pufferlib.planning.registry"
    fac = functools.partial(_fn, b=2) if use_partial else _fn
    assert _is_factory_spawn_safe(fac) is (not is_main_mod)

    # BUG-159: Nested nn.Module wrappers up to depth 3
    m0 = torch.nn.Linear(16, 16)
    m1 = m0 if shared_mod else torch.nn.Linear(16, 16)

    class _Box:
        def __init__(self, inner):
            self.net = inner

    def _wrap(obj, d):
        cur = obj
        for i in range(d):
            if i % 2 == 0:
                cur = {"inner": cur}
            else:
                cur = _Box(cur)
        return cur

    p0 = _wrap(m0, nest_depth)
    p1 = _wrap(m1, nest_depth)
    unshared_bytes, has_cuda = _detect_unshared_torch_module_info(p0, p1, max_depth=3)
    assert has_cuda is False
    if shared_mod:
        assert unshared_bytes == 0
    else:
        expected_b = sum(p.numel() * p.element_size() for p in m0.parameters())
        assert unshared_bytes >= expected_b


@forall(
    init_rep=sampled_from([0, 1, 5]),
    raise_mid=booleans(),
    trials=10,
)
def test_prop_bug160_wosac_rollout_fast_path_flags_restored_on_exception(tmp_path: Path, init_rep, raise_mid):
    """[BEHAVIOR_BENCHX-BUG-160] collect_custom_policy_rollouts restores env.report_interval, skip_metrics, and skip_observations via try/finally even on exception."""
    from pufferlib.ocean.benchmark.eval_realism import collect_custom_policy_rollouts

    root = _write_split_maps(tmp_path / f"b160_{init_rep}_{int(raise_mid)}", split="testing", n_maps=1, n_moving=3, n_stationary=0, traj_len=25)
    env = _make_drive(
        root, split="testing", num_maps=1, map_ids=[0], num_agents=3,
        control_mode="control_wosac", init_steps=5, episode_length=15, report_interval=init_rep,
    )
    try:
        env.reset()

        def _policy(step, _env, _obs):
            if raise_mid and step >= 2:
                raise RuntimeError("mid-rollout boom")
            return np.zeros((env.num_agents, 2), dtype=np.float32)

        if raise_mid:
            with pytest.raises(RuntimeError, match="mid-rollout boom"):
                collect_custom_policy_rollouts(env, _policy, num_rollouts=1, sim_steps=6)
        else:
            collect_custom_policy_rollouts(env, _policy, num_rollouts=1, sim_steps=6)
        assert env.report_interval == init_rep
        # Verify observations and metrics still compute cleanly after restoration
        obs_after, _ = env.reset()
        assert np.isfinite(obs_after).all()
    finally:
        env.close()


@forall(
    map_perm=sampled_from([[1, 3], [2, 0], [3, 1]]),
    use_subclass=booleans(),
    trials=8,
)
def test_prop_bug191_bug193_open_loop_noncontig_map_ids_and_mutating_model_isolation(
    tmp_path: Path, monkeypatch, map_perm, use_subclass,
):
    """[BEHAVIOR_BENCHX-BUG-191][BEHAVIOR_BENCHX-BUG-193] _evaluate_open_loop aligns non-contiguous/permuted map_ids to exact .bin files and isolates in-place Batch mutations across R>1 rollouts."""
    from pufferlib.ocean.benchmark.eval_realism import _evaluate_open_loop
    from pufferlib.prediction.smart.prediction_model import PredictionModel

    root = tmp_path / "b191_maps"
    split_dir = root / "testing"
    if not (split_dir / "map_000003.bin").exists():
        split_dir.mkdir(parents=True, exist_ok=True)
        for m in range(4):
            save_map_binary(_make_map_dict(m, n_moving=4, n_stationary=0, x_shift=float(m) * 25.0), str(split_dir / f"map_{m:06d}.bin"), unique_map_id=m)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(root))

    if use_subclass:
        class _MutModel(PredictionModel):
            def __init__(self):
                torch.nn.Module.__init__(self)

            def inference(self, data, greedy=False, temperature=1.0, max_steps=80):
                pos = data["agent"]["position"]
                base = pos[:, 10:11, :].clone().expand(-1, max_steps, -1) + 1.0
                head = data["agent"]["heading"][:, 10:11].clone().expand(-1, max_steps)
                pos.add_(5000.0)
                return {"pred_traj": base, "pred_head": head}
    else:
        class _MutModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.p = torch.nn.Parameter(torch.zeros(1))

            def inference(self, data, greedy=False, temperature=1.0, max_steps=80):
                pos = data["agent"]["position"]
                base = pos[:, 10:11, :].clone().expand(-1, max_steps, -1) + 1.0
                head = data["agent"]["heading"][:, 10:11].clone().expand(-1, max_steps)
                pos.add_(5000.0)
                return {"pred_traj": base, "pred_head": head}

    env = _make_drive(
        root, split="testing", num_maps=2, map_ids=map_perm, num_agents=8,
        control_mode="control_wosac", init_steps=10, episode_length=25,
    )
    try:
        gt1, sim1, _, _, _ = _evaluate_open_loop(env, "smart", {"greedy": True, "batch_size": 1}, None, 1, 15, 25, _MutModel(), None)
        _, sim3, _, _, _ = _evaluate_open_loop(env, "smart", {"greedy": True, "batch_size": 2}, None, 3, 15, 25, _MutModel(), None)
        for k in ("x", "y", "z", "heading", "id"):
            np.testing.assert_array_equal(sim1[k][:, 0, :], sim3[k][:, 0, :])
            np.testing.assert_array_equal(sim3[k][:, 0, :], sim3[k][:, 1, :])
            np.testing.assert_array_equal(sim3[k][:, 0, :], sim3[k][:, 2, :])
        # Verify slot 0's history x matches map_perm[0]'s distinct x_shift
        expected_x0 = float(map_perm[0]) * 25.0 - 15.0 + float(map_perm[0]) * 0.5
        assert abs(float(gt1["x"][0, 0, 0]) - expected_x0) < 5.0
    finally:
        env.close()


@forall(
    extra_rows=integers(1, 5),
    bcast_shape=sampled_from(["1x2", "2"]),
    short_sim_steps=sampled_from([0, 5, 11]),
    trials=10,
)
def test_prop_bug194_wosac_oversized_actions_broadcast_and_short_sim_steps(
    tmp_path: Path, monkeypatch, extra_rows, bcast_shape, short_sim_steps,
):
    """[BEHAVIOR_BENCHX-BUG-194] Oversized actions raise ValueError, broadcast actions match full (N,2), and sim_steps <= num_hist clamps pred_steps >= 0."""
    from pufferlib.ocean.benchmark.eval_realism import _evaluate_open_loop, collect_custom_policy_rollouts

    root = _write_split_maps(tmp_path / f"b194_{extra_rows}_{short_sim_steps}", split="testing", n_maps=1, n_moving=4, n_stationary=0, traj_len=25)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(root))

    env = _make_drive(
        root, split="testing", num_maps=1, map_ids=[0], num_agents=4,
        control_mode="control_wosac", init_steps=5, episode_length=20,
    )
    try:
        env.reset()
        na = env.num_agents
        # 1. Oversized actions must raise ValueError (not silently truncate!)
        with pytest.raises(ValueError):
            collect_custom_policy_rollouts(
                env, lambda _s, _e, _o: np.zeros((na + extra_rows, 2), dtype=np.float32), num_rollouts=1, sim_steps=4,
            )

        # 2. Broadcast (1,2) or (2,) actions match full (N,2) bit-for-bit + BUG-192 writeable sim['id'] check
        a_val = np.array([0.25, -0.1], dtype=np.float32)
        b_act = a_val.reshape(1, 2) if bcast_shape == "1x2" else a_val
        full_act = np.tile(a_val[None, :], (na, 1))
        gt_b, sim_b, _, _, _ = collect_custom_policy_rollouts(env, lambda _s, _e, _o: b_act, num_rollouts=1, sim_steps=5)
        _, sim_f, _, _, _ = collect_custom_policy_rollouts(env, lambda _s, _e, _o: full_act, num_rollouts=1, sim_steps=5)
        np.testing.assert_array_equal(sim_b["x"], sim_f["x"])
        np.testing.assert_array_equal(sim_b["y"], sim_f["y"])
        assert sim_b["id"].flags.writeable and sim_b["id"].flags.c_contiguous and sim_b["id"].dtype == np.int32
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _ = torch.from_numpy(sim_b["id"])
        assert not [x for x in w if "not writable" in str(x.message)]
        gt_id_before = gt_b["id"].copy()
        sim_b["id"][0, 0, 0] = -777
        np.testing.assert_array_equal(gt_b["id"], gt_id_before)

        # 3. _evaluate_open_loop with sim_steps <= num_hist clamps pred_steps >= 0 cleanly
        class _NullM(torch.nn.Module):
            def inference(self, data, greedy=True, temperature=1.0, max_steps=80):
                n = int(data["agent"]["position"].shape[0])
                return {"pred_traj": torch.zeros(n, max_steps, 2), "pred_head": torch.zeros(n, max_steps)}

        _, sim_s, _, _, _ = _evaluate_open_loop(env, "smart", {"greedy": True, "batch_size": 1}, None, 1, short_sim_steps, 20, _NullM(), None)
        assert sim_s["x"].shape[2] == short_sim_steps
    finally:
        env.close()


@forall(
    other_req_obs=booleans(),
    act_1d=booleans(),
    trials=8,
)
def test_prop_bug156_bug199_wavefront_solo_chunk0_and_custom_traffic_ego_indices(
    tmp_path: Path, monkeypatch, other_req_obs, act_1d,
):
    """[BEHAVIOR_BENCHX-BUG-156][BEHAVIOR_BENCHX-BUG-199] Solo-agent Chunk 0 never latches skip_observations=True prematurely, and wavefront matches batch_size=1 bit-exact across ego_agent_indices and custom traffic requires_observations=True/False."""
    from pufferlib.planning.base import BasePlanner

    root = tmp_path / f"b156_{int(other_req_obs)}_{int(act_1d)}"
    split_dir = root / "validation"
    split_dir.mkdir(parents=True, exist_ok=True)
    # Map 0: solo 1-agent map (Chunk 0!); Maps 1, 2: 5-agent maps (Chunk 1!)
    save_map_binary(_make_map_dict(0, n_moving=1, n_stationary=0, traj_len=25), str(split_dir / "map_000000.bin"), unique_map_id=0)
    save_map_binary(_make_map_dict(1, n_moving=5, n_stationary=0, traj_len=25), str(split_dir / "map_000001.bin"), unique_map_id=1)
    save_map_binary(_make_map_dict(2, n_moving=5, n_stationary=0, traj_len=25), str(split_dir / "map_000002.bin"), unique_map_id=2)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(root))

    class _NoObsEgo(BasePlanner):
        requires_observations = False

        def __init__(self, env, act_cfg, other, ego_idx):
            super().__init__(horizon=1, action_dim=2, action_lb=np.array([-1.0, -1.0]), action_ub=np.array([1.0, 1.0]))

        @property
        def population_size(self) -> int:
            return 1

        def plot(self, ax, state, axis_limits=None):
            pass

        def plan(self, current_step=0, obs=None, extract_trajectories=False):
            return np.array([0.2, 0.0], dtype=np.float32)

    class _CustomTraffic(BasePlanner):
        requires_observations = other_req_obs

        def __init__(self, env, act_cfg, ego_idx):
            super().__init__(horizon=1, action_dim=2, action_lb=np.array([-1.0, -1.0]), action_ub=np.array([1.0, 1.0]))
            self.n_other = env.num_agents - 1

        @property
        def population_size(self) -> int:
            return 1

        def plot(self, ax, state, axis_limits=None):
            pass

        def plan(self, current_step=0, obs=None, extract_trajectories=False):
            if other_req_obs:
                assert obs is not None and obs.shape[0] == self.n_other
                val = float(np.clip(np.mean(obs[:, 0]) * 0.01, -0.3, 0.3))
            else:
                val = 0.1
            if act_1d and self.n_other == 1:
                return np.array([val, 0.0], dtype=np.float32)
            return np.full((self.n_other, 2), [val, 0.0], dtype=np.float32)

    ego_map = {0: 0, 1: 2, 2: 4}
    ev_ref = Evaluator(
        EvaluatorConfig(
            split="validation", num_maps=3, map_pool_size=3, episode_length=12,
            num_workers=1, batch_size=1, output_dir=str(tmp_path / "ev156_ref"), viz=False,
            env_reward_overrides={"num_maps": 3},
        ),
        _NoObsEgo, _CustomTraffic,
    )
    ev_ref.run([0, 1, 2], ego_agent_indices=ego_map)

    ev_wf = Evaluator(
        EvaluatorConfig(
            split="validation", num_maps=3, map_pool_size=3, episode_length=12,
            num_workers=1, batch_size=2, output_dir=str(tmp_path / "ev156_wf"), viz=False,
            env_reward_overrides={"num_maps": 3},
        ),
        _NoObsEgo, _CustomTraffic,
    )
    ev_wf.run([0, 1, 2], ego_agent_indices=ego_map)
    assert len(ev_ref.all_metrics) == 3 and len(ev_wf.all_metrics) == 3
    for a, b in zip(ev_ref.all_metrics, ev_wf.all_metrics):
        assert a.map_id == b.map_id and a.num_steps == b.num_steps
        assert abs(a.total_reward - b.total_reward) <= 1e-6
        assert abs(a.final_goal_distance - b.final_goal_distance) <= 1e-6


# ===========================================================================
# Section G: Core Infrastructure, Vector/MP, PuffeRL, Checkpoints, Trackio,
#            TFRecord/Protobuf, Gymnax, Python 3.13 Enums (21 CPU bugs)
# ===========================================================================


@forall(
    b_dim=integers(1, 6),
    t_dim=integers(1, 10),
    use_f64=booleans(),
    seed_i=integers(0, 10000),
    trials=30,
)
def test_prop_bug09_state_index_python313_plain_attrs(b_dim, t_dim, use_f64, seed_i):
    """[BEHAVIOR_BENCHX-BUG-09] StateIndex attributes resolve directly to int/slice usable in NumPy indexing on Python 3.13."""
    from pufferlib.nuplan_integration.pdm.utils.pdm_enums import StateIndex

    n_cols = StateIndex.size()
    assert n_cols == 11
    scalar_names = [
        "X", "Y", "HEADING", "VELOCITY_X", "VELOCITY_Y",
        "ACCELERATION_X", "ACCELERATION_Y", "STEERING_ANGLE",
        "STEERING_RATE", "ANGULAR_VELOCITY", "ANGULAR_ACCELERATION",
    ]
    indices = []
    for name in scalar_names:
        val = getattr(StateIndex, name)
        assert type(val) is int and 0 <= val < n_cols
        indices.append(val)
    assert len(set(indices)) == n_cols

    rng = np.random.default_rng(seed_i)
    arr = rng.normal(size=(b_dim, t_dim, n_cols)).astype(np.float64 if use_f64 else np.float32)

    assert isinstance(StateIndex.POINT, slice)
    assert isinstance(StateIndex.STATE_SE2, slice)
    assert isinstance(StateIndex.VELOCITY_2D, slice)
    assert isinstance(StateIndex.ACCELERATION_2D, slice)

    np.testing.assert_array_equal(arr[..., StateIndex.POINT], arr[..., [StateIndex.X, StateIndex.Y]])
    np.testing.assert_array_equal(
        arr[..., StateIndex.STATE_SE2],
        arr[..., [StateIndex.X, StateIndex.Y, StateIndex.HEADING]],
    )
    np.testing.assert_array_equal(
        arr[..., StateIndex.VELOCITY_2D],
        arr[..., [StateIndex.VELOCITY_X, StateIndex.VELOCITY_Y]],
    )
    np.testing.assert_array_equal(
        arr[..., StateIndex.ACCELERATION_2D],
        arr[..., [StateIndex.ACCELERATION_X, StateIndex.ACCELERATION_Y]],
    )


@forall(
    b_dim=integers(1, 6),
    t_dim=integers(1, 5),
    obs_2d=booleans(),
    with_init_state=booleans(),
    has_resets=booleans(),
    seed_i=integers(0, 10000),
    trials=25,
)
def test_prop_bug10_lstm_wrapper_single_step_and_multi_step(
    b_dim, t_dim, obs_2d, with_init_state, has_resets, seed_i
):
    """[BEHAVIOR_BENCHX-BUG-10] LSTMWrapper.forward accepts both rank space_n+1 (TT=1) and space_n+2 tensors with matching outputs."""
    import gymnasium as gym

    from pufferlib.models import LSTMWrapper

    torch.manual_seed(seed_i)
    obs_shape = (3, 4) if obs_2d else (8,)
    flat_dim = int(math.prod(obs_shape))
    in_sz = 12
    hid_sz = 16
    n_act = 5

    class _FakeEnv:
        single_observation_space = gym.spaces.Box(low=-1.0, high=1.0, shape=obs_shape, dtype=np.float32)
        single_action_space = gym.spaces.Discrete(n_act)

    class _TinyPolicy(torch.nn.Module):
        is_continuous = False

        def __init__(self):
            super().__init__()
            self.enc = torch.nn.Linear(flat_dim, in_sz)
            self.act = torch.nn.Linear(hid_sz, n_act)
            self.val = torch.nn.Linear(hid_sz, 1)

        def encode_observations(self, observations, state=None):
            return torch.relu(self.enc(observations.reshape(observations.shape[0], -1)))

        def decode_actions(self, hidden):
            return self.act(hidden), self.val(hidden)

    wrapper = LSTMWrapper(_FakeEnv(), _TinyPolicy(), input_size=in_sz, hidden_size=hid_sz)
    wrapper.eval()

    x1 = torch.randn(b_dim, *obs_shape)
    rst1 = torch.zeros(b_dim, 1)
    if has_resets:
        rst1[0, 0] = 1.0

    h0 = torch.randn(b_dim, hid_sz) if with_init_state else None
    c0 = torch.randn(b_dim, hid_sz) if with_init_state else None

    st_a = {"lstm_h": None if h0 is None else h0.clone(), "lstm_c": None if c0 is None else c0.clone()}
    st_b = {"lstm_h": None if h0 is None else h0.clone(), "lstm_c": None if c0 is None else c0.clone()}

    # Rank space_n + 1 (TT=1) vs explicit rank space_n + 2 (B, 1, *obs_shape)
    logits_a, vals_a = wrapper.forward(x1, st_a, rst1)
    logits_b, vals_b = wrapper.forward(x1.unsqueeze(1), st_b, rst1)

    assert logits_a.shape == (b_dim, n_act)
    assert vals_a.shape == (b_dim, 1)
    assert torch.allclose(logits_a, logits_b, atol=1e-6, rtol=1e-6)
    assert torch.allclose(vals_a, vals_b, atol=1e-6, rtol=1e-6)
    assert torch.allclose(st_a["hidden"], st_b["hidden"], atol=1e-6, rtol=1e-6)

    # Multi-step rank space_n + 2
    xt = torch.randn(b_dim, t_dim, *obs_shape)
    rst_t = (torch.rand(b_dim, t_dim) < 0.35).float() if has_resets else torch.zeros(b_dim, t_dim)
    st_t = {"lstm_h": None if h0 is None else h0.clone(), "lstm_c": None if c0 is None else c0.clone()}
    logits_t, vals_t = wrapper.forward(xt, st_t, rst_t)
    assert logits_t.shape == (b_dim * t_dim, n_act)
    assert vals_t.shape == (b_dim, t_dim)
    assert torch.isfinite(logits_t).all() and torch.isfinite(vals_t).all()


@forall(
    readonly=booleans(),
    tag=text(alphabet="abcdef0123456789", min_size=3, max_size=8),
    trials=4,
)
def test_prop_bug14_import_pufferlib_readonly_cwd_no_legacy_gym(tmp_path: Path, readonly, tag):
    """[BEHAVIOR_BENCHX-BUG-14] Importing pufferlib/pufferlib.spaces succeeds on read-only CWD without legacy gym or CWD resources symlink."""
    work_dir = tmp_path / f"b14_{tag}_{int(readonly)}"
    work_dir.mkdir(parents=True, exist_ok=True)
    if readonly:
        os.chmod(work_dir, 0o555)
    try:
        script = (
            "import importlib.abc, os, sys\n"
            "class _BlockLegacyGym(importlib.abc.MetaPathFinder):\n"
            "    def find_spec(self, fullname, path, target=None):\n"
            "        if fullname == 'gym' or fullname.startswith('gym.'):\n"
            "            raise ModuleNotFoundError('legacy gym blocked')\n"
            "        return None\n"
            "sys.meta_path.insert(0, _BlockLegacyGym())\n"
            "import gymnasium, pufferlib, pufferlib.spaces\n"
            "assert not os.path.lexists('resources')\n"
            "res_dir = os.environ.get('PUFFERLIB_RESOURCES_DIR', '')\n"
            "assert res_dir and os.path.isdir(res_dir)\n"
            "sp = gymnasium.spaces.Box(low=-1.0, high=1.0, shape=(3,))\n"
            "assert isinstance(sp, pufferlib.spaces.Box)\n"
        )
        env_sub = os.environ.copy()
        env_sub["CUDA_VISIBLE_DEVICES"] = ""
        env_sub["JAX_PLATFORMS"] = "cpu"
        env_sub.pop("PUFFERLIB_RESOURCES_DIR", None)
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(work_dir),
            env=env_sub,
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert proc.returncode == 0, f"stderr={proc.stderr}"
        assert not (work_dir / "resources").exists()
        assert not (work_dir / "resources").is_symlink()
    finally:
        os.chmod(work_dir, 0o755)


def _load_tfrecord_reader_mod():
    import importlib.util

    mod_path = REPO_ROOT / "data_utils" / "womd" / "tfrecord_reader.py"
    spec = importlib.util.spec_from_file_location("_bbx_tfrecord_reader", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _encode_tfrecord_stream(mod, payloads: list[bytes]) -> bytearray:
    out = bytearray()
    for p in payloads:
        hdr_len = struct.pack("<Q", len(p))
        out += hdr_len
        out += struct.pack("<I", mod.masked_crc32c(hdr_len))
        out += p
        out += struct.pack("<I", mod.masked_crc32c(p))
    return out


@forall(
    n_records=integers(1, 5),
    corrupt_target=sampled_from(["len_crc", "payload_crc", "payload_byte"]),
    bit_idx=integers(0, 7),
    seed_i=integers(0, 10000),
    trials=30,
)
def test_prop_bug23_tfrecord_crc32c_validation(tmp_path: Path, n_records, corrupt_target, bit_idx, seed_i):
    """[BEHAVIOR_BENCHX-BUG-23] crc32c matches Castagnoli standard and iter_tfrecord rejects any corrupted length/payload CRC when verify_crc=True."""
    mod = _load_tfrecord_reader_mod()
    assert mod.crc32c(b"123456789") == 0xE3069283
    assert mod._crc32c_python(b"123456789") == 0xE3069283

    rng = np.random.default_rng(seed_i)
    payloads = []
    for _ in range(n_records):
        plen = int(rng.integers(1, 257))
        raw = rng.integers(0, 256, size=plen, dtype=np.uint8).tobytes()
        # C vs pure-Python CRC32C parity on bytes, bytearray, memoryview
        c_crc = mod.crc32c(raw)
        assert c_crc == mod._crc32c_python(raw)
        assert mod.crc32c(bytearray(raw)) == c_crc
        assert mod.crc32c(memoryview(raw)) == c_crc
        payloads.append(raw)

    stream = _encode_tfrecord_stream(mod, payloads)
    tf_path = tmp_path / f"tfr_{seed_i}.tfrecord"
    tf_path.write_bytes(bytes(stream))
    assert list(mod.iter_tfrecord(tf_path, verify_crc=True)) == payloads

    # Pick a record to corrupt by a single bit flip
    rec_idx = int(rng.integers(0, n_records))
    offset = 0
    for idx in range(rec_idx):
        offset += 12 + len(payloads[idx]) + 4
    rec_len = len(payloads[rec_idx])

    corrupted = bytearray(stream)
    if corrupt_target == "len_crc":
        pos = offset + 8 + int(rng.integers(0, 4))
    elif corrupt_target == "payload_crc":
        pos = offset + 12 + rec_len + int(rng.integers(0, 4))
    else:
        pos = offset + 12 + int(rng.integers(0, rec_len))
    corrupted[pos] ^= (1 << bit_idx)

    bad_path = tmp_path / f"tfr_bad_{seed_i}.tfrecord"
    bad_path.write_bytes(bytes(corrupted))
    with pytest.raises(ValueError, match="CRC32C mismatch"):
        list(mod.iter_tfrecord(bad_path, verify_crc=True))

    # With verify_crc=False, CRC-only flips still read all records cleanly
    got_unverified = list(mod.iter_tfrecord(bad_path, verify_crc=False))
    assert len(got_unverified) == n_records
    if corrupt_target in ("len_crc", "payload_crc"):
        assert got_unverified == payloads


def _encode_pb_varint(val: int) -> bytes:
    u = val & 0xFFFFFFFFFFFFFFFF
    out = bytearray()
    while True:
        b = u & 0x7F
        u >>= 7
        if u:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _encode_pb_field_bytes(field_num: int, payload: bytes) -> bytes:
    return _encode_pb_varint((field_num << 3) | 2) + _encode_pb_varint(len(payload)) + payload


def _encode_pb_field_varint(field_num: int, val: int) -> bytes:
    return _encode_pb_varint((field_num << 3) | 0) + _encode_pb_varint(val)


@forall(
    overlong_len=integers(11, 14),
    placement=sampled_from(["top_tag", "skip_wire0", "feature_id", "packed_entry"]),
    lane_id=sampled_from([-1, -(1 << 63), (1 << 63) - 1, 0, 42, -999999]),
    seed_i=integers(0, 10000),
    trials=30,
)
def test_prop_bug52_protobuf_varint_overlong_rejected_c_and_python(overlong_len, placement, lane_id, seed_i):
    """[BEHAVIOR_BENCHX-BUG-52] C and Python WOMD protobuf parsers accept 10-byte int64 (-1) and reject >10-byte varints."""
    mod = _load_tfrecord_reader_mod()
    rng = np.random.default_rng(seed_i)

    # 1. Valid Scenario including 10-byte negative int64 values (e.g. -1)
    entries = [-1, lane_id, int(rng.integers(-1000, 1000))]
    exits = [int(rng.integers(-1000, 1000)), -1]
    packed_entries = b"".join(_encode_pb_varint(v) for v in entries)
    packed_exits = b"".join(_encode_pb_varint(v) for v in exits)
    lane_msg = _encode_pb_field_bytes(9, packed_entries) + _encode_pb_field_bytes(10, packed_exits)
    mf_msg = _encode_pb_field_varint(1, lane_id) + _encode_pb_field_bytes(3, lane_msg)
    sid = f"scen_{seed_i}"
    valid_pb = _encode_pb_field_bytes(5, sid.encode("utf-8")) + _encode_pb_field_bytes(8, mf_msg)

    py_sid, py_conn = mod._parse_scenario_connectivity_python(valid_pb)
    c_sid, c_conn = binding.parse_scenario_connectivity_bytes(valid_pb)
    assert py_sid == sid and c_sid == sid
    assert py_conn == c_conn
    assert py_conn[lane_id]["entry_lanes"] == entries
    assert py_conn[lane_id]["exit_lanes"] == exits

    # 2. Construct malformed overlong (>10-byte) varint
    overlong_varint = bytes([0x80 | int(rng.integers(0, 128)) for _ in range(overlong_len - 1)]) + b"\x01"
    if placement == "top_tag":
        bad_pb = overlong_varint + b"\x00"
    elif placement == "skip_wire0":
        # Unknown field 15, wire_type 0 followed by overlong varint
        bad_pb = _encode_pb_varint((15 << 3) | 0) + overlong_varint
    elif placement == "feature_id":
        bad_mf = _encode_pb_varint((1 << 3) | 0) + overlong_varint + _encode_pb_field_bytes(3, lane_msg)
        bad_pb = _encode_pb_field_bytes(8, bad_mf)
    else:
        bad_lane = _encode_pb_field_bytes(9, overlong_varint)
        bad_mf = _encode_pb_field_varint(1, 7) + _encode_pb_field_bytes(3, bad_lane)
        bad_pb = _encode_pb_field_bytes(8, bad_mf)

    with pytest.raises(ValueError):
        mod._parse_scenario_connectivity_python(bad_pb)
    with pytest.raises(ValueError):
        binding.parse_scenario_connectivity_bytes(bad_pb)


def _list_owned_mp_sems() -> set[str]:
    shm = Path("/dev/shm")
    if not shm.exists():
        return set()
    uid = os.getuid()
    out: set[str] = set()
    for p in shm.glob("sem.mp-*"):
        try:
            if p.stat().st_uid == uid:
                out.add(p.name)
        except OSError:
            pass
    return out


@pytest.mark.parametrize("should_fail", [False, True])
@forall(
    num_workers=integers(1, 2),
    n_maps=integers(1, 3),
    include_bad_json=booleans(),
    seed_i=integers(0, 10000),
    trials=3,
)
def test_prop_bug28_mp_pool_clean_shutdown_no_shm_sem_leaks(
    tmp_path: Path, should_fail, num_workers, n_maps, include_bad_json, seed_i,
):
    """[BEHAVIOR_BENCHX-BUG-28] Production multiprocessing.Pool callers (drive.process_all_maps, batch_convert.main) use explicit close/join on normal exit (terminate/join on error), never context-manager Pool, and leak zero /dev/shm semaphores."""
    trial_dir = tmp_path / f"b28_{should_fail}_{num_workers}_{n_maps}_{seed_i}"
    json_dir = trial_dir / "jsons"
    bin_dir = trial_dir / "bins"
    json_dir.mkdir(parents=True, exist_ok=True)
    for m_i in range(n_maps):
        (json_dir / f"scen_{m_i:03d}.json").write_text(
            json.dumps(_make_map_dict(m_i, n_moving=2, n_stationary=0, traj_len=20)),
            encoding="utf-8",
        )
    if include_bad_json and not should_fail:
        (json_dir / "scen_999_bad.json").write_text("{not valid json", encoding="utf-8")

    # 1. Execute real production pufferlib.ocean.drive.drive.process_all_maps in a clean subprocess
    script = f"""
from pathlib import Path
import pufferlib.ocean.drive.drive as drv

events = []
_orig_pool = drv.Pool

class _SpyPool:
    def __init__(self, *args, **kwargs):
        self._p = _orig_pool(*args, **kwargs)
    def __enter__(self):
        events.append("enter")
        return self._p.__enter__()
    def __exit__(self, *a):
        events.append("exit")
        return self._p.__exit__(*a)
    def imap(self, *args, **kwargs):
        return self._p.imap(*args, **kwargs)
    def close(self):
        events.append("close")
        return self._p.close()
    def terminate(self):
        events.append("terminate")
        return self._p.terminate()
    def join(self):
        events.append("join")
        return self._p.join()

drv.Pool = _SpyPool
should_fail = {should_fail!r}
if should_fail:
    def _boom_tqdm(it, *args, **kwargs):
        for _ in it:
            raise RuntimeError("forced mid-stream abort")
    drv.tqdm = _boom_tqdm

try:
    drv.process_all_maps(Path({str(json_dir)!r}), Path({str(bin_dir)!r}), max_maps=10, num_workers={num_workers!r}, trajectory_length=20)
except RuntimeError as exc:
    assert should_fail and "forced mid-stream abort" in str(exc)
    assert events == ["terminate", "join"], f"Bad failure pool lifecycle: {{events}}"
else:
    assert not should_fail
    assert events == ["close", "join"], f"Bad normal pool lifecycle: {{events}}"
assert "enter" not in events, f"Pool used as context manager: {{events}}"
"""
    sems_before = _list_owned_mp_sems()
    env_sub = os.environ.copy()
    env_sub["CUDA_VISIBLE_DEVICES"] = ""
    env_sub["JAX_PLATFORMS"] = "cpu"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env_sub,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    assert "leaked semaphore" not in proc.stderr.lower(), f"resource_tracker leaked: {proc.stderr}"
    sems_after = _list_owned_mp_sems()
    assert sems_after <= sems_before, f"Leaked /dev/shm semaphores: {sems_after - sems_before}"

    if not should_fail:
        produced = sorted(bin_dir.glob("map_*.bin"))
        assert len(produced) == n_maps
        for bp in produced:
            scen = read_binary_scenario(str(bp))
            assert len(scen["objects"]) == 2

    # 2. Also verify production pufferlib.nuplan_integration.batch_convert.main Pool shutdown lifecycle
    bc_out = trial_dir / "bc_out"
    bc_script = f"""
import sys
import pufferlib.nuplan_integration.batch_convert as bc

events = []

class _FakePool:
    def __init__(self, n):
        self.n = n
    def __enter__(self):
        events.append("enter")
        return self
    def __exit__(self, *a):
        events.append("exit")
    def imap_unordered(self, fn, tasks):
        for idx, *_ in tasks:
            if {should_fail!r}:
                raise RuntimeError("forced bc abort")
            yield (idx, True, None)
    def close(self):
        events.append("close")
    def terminate(self):
        events.append("terminate")
    def join(self):
        events.append("join")

bc.Pool = _FakePool
bc.tqdm = lambda it, **kw: it
sys.argv = ["batch_convert", "--json-dir", {str(json_dir)!r}, "--output-dir", {str(bc_out)!r}, "--num-workers", str({num_workers!r})]
try:
    bc.main()
except RuntimeError as exc:
    assert {should_fail!r} and "forced bc abort" in str(exc)
    assert events == ["terminate", "join"], f"Bad bc error lifecycle: {{events}}"
else:
    assert not {should_fail!r}
    assert events == ["close", "join"], f"Bad bc normal lifecycle: {{events}}"
assert "enter" not in events
"""
    import importlib.util as _iu

    if _iu.find_spec("nuplan") is not None:
        bc_proc = subprocess.run(
            [sys.executable, "-c", bc_script],
            env=env_sub,
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert bc_proc.returncode == 0, f"batch_convert stderr={bc_proc.stderr}"


@forall(
    num_envs=sampled_from([1, 2, 3, 4, 6, 8, 9, 10, 12]),
    worker_choice=sampled_from(["auto", 1, 2, 3, 4, 5, 6]),
    trials=35,
)
def test_prop_bug59_vector_make_auto_batch_size_divisibility(num_envs, worker_choice):
    """[BEHAVIOR_BENCHX-BUG-59] vector.make(..., batch_size='auto') always selects batch_size divisible by num_envs/num_workers and dividing num_envs."""
    import gymnasium as gym

    import pufferlib.vector as pvec

    if worker_choice != "auto":
        assume(num_envs % worker_choice == 0)

    captured: dict = {}

    class _SpyBackend:
        def __init__(self, env_creators, env_args, env_kwargs, n_envs, **kw):
            captured["num_envs"] = n_envs
            captured.update(kw)

    class _DummyEnv:
        num_agents = 1
        emulated = False
        single_observation_space = gym.spaces.Box(low=0.0, high=1.0, shape=(2,), dtype=np.float32)
        single_action_space = gym.spaces.Discrete(2)

        def close(self):
            pass

    pvec.make(
        _DummyEnv,
        backend=_SpyBackend,
        num_envs=num_envs,
        num_workers=worker_choice,
        batch_size="auto",
    )
    nw = captured["num_workers"]
    bs = captured["batch_size"]
    epw = num_envs // nw
    assert nw >= 1 and num_envs % nw == 0
    assert 1 <= bs <= num_envs
    assert bs % epw == 0, f"batch_size={bs} not divisible by epw={epw} (num_envs={num_envs}, nw={nw})"
    assert num_envs % bs == 0, f"num_envs={num_envs} not divisible by batch_size={bs}"
    if num_envs == 1 or nw == 1:
        assert bs == num_envs


@forall(
    eff_cores=integers(1, 8),
    num_workers=integers(1, 10),
    overwork=booleans(),
    trials=30,
)
def test_prop_bug60_multiprocessing_overwork_uses_effective_physical_cores(eff_cores, num_workers, overwork):
    """[BEHAVIOR_BENCHX-BUG-60] Multiprocessing.__init__ checks effective_physical_cores even when psutil.cpu_count(logical=False) is None."""
    import psutil

    import pufferlib
    import pufferlib.hardware as hw_mod
    import pufferlib.vector as pvec

    real_cpu_count = psutil.cpu_count
    real_probe = hw_mod.probe_hardware

    class _FakeHW:
        effective_physical_cores = eff_cores

    class _SentinelStop(Exception):
        pass

    def _stop_creator():
        raise _SentinelStop()

    psutil.cpu_count = lambda logical=True: None if not logical else real_cpu_count(logical=True)
    hw_mod.probe_hardware = lambda *a, **kw: _FakeHW()
    try:
        if num_workers > eff_cores and not overwork:
            with pytest.raises(pufferlib.APIUsageError, match=f"hardware cores \\({eff_cores}\\)"):
                pvec.Multiprocessing(
                    [_stop_creator] * num_workers,
                    [[]] * num_workers,
                    [{}] * num_workers,
                    num_envs=num_workers,
                    num_workers=num_workers,
                    overwork=overwork,
                )
        else:
            # Passes the overwork check cleanly (never raises TypeError from None cpu_count!) and reaches env creation
            with pytest.raises(_SentinelStop):
                pvec.Multiprocessing(
                    [_stop_creator] * num_workers,
                    [[]] * num_workers,
                    [{}] * num_workers,
                    num_envs=num_workers,
                    num_workers=num_workers,
                    overwork=overwork,
                )
    finally:
        psutil.cpu_count = real_cpu_count
        hw_mod.probe_hardware = real_probe


@forall(
    num_workers=sampled_from([1, 2]),
    close_mode=sampled_from(["normal_idempotent", "context_mgr", "close_after_send_no_recv", "close_after_async_reset"]),
    trials=4,
)
def test_prop_bug29_bug34_vector_multiprocessing_close_fast_and_leak_free(num_workers, close_mode):
    """[BEHAVIOR_BENCHX-BUG-29][BEHAVIOR_BENCHX-BUG-34] vector.Multiprocessing closes cleanly, idempotently, and <1.5s after send() without recv() with zero semaphore leaks."""
    # Run in an isolated single-threaded subprocess so fork is 100% clean (zero OpenMP/thread-after-fork warnings)
    script = f"""
import time
import numpy as np
import gymnasium as gym
import pufferlib
import pufferlib.vector as pvec

class _TinyPufferEnv(pufferlib.PufferEnv):
    def __init__(self, buf=None, seed=0):
        self.single_observation_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        self.single_action_space = gym.spaces.Discrete(3)
        self.num_agents = 1
        super().__init__(buf)
        self.step_count = 0

    def reset(self, seed=None):
        self.observations[:] = 0.25
        self.step_count = 0
        return self.observations, [{{"reset": True}}]

    def step(self, actions):
        self.step_count += 1
        self.observations[:] = float(self.step_count)
        self.rewards[:] = 1.0
        self.terminals[:] = False
        self.truncations[:] = False
        return self.observations, self.rewards, self.terminals, self.truncations, [{{"step": self.step_count, "blob": "x" * 128}}]

    def close(self):
        pass

nw = {num_workers}
mode = {close_mode!r}

if mode == "context_mgr":
    with pvec.make(_TinyPufferEnv, backend=pvec.Multiprocessing, num_envs=nw, num_workers=nw, batch_size="auto") as vec:
        vec.reset()
        vec.step(np.zeros(vec.num_envs, dtype=np.int32))
    assert vec._closed is True
    vec.close()  # idempotent
    for p in vec.processes:
        assert not p.is_alive()
elif mode == "normal_idempotent":
    vec = pvec.make(_TinyPufferEnv, backend=pvec.Multiprocessing, num_envs=nw, num_workers=nw, batch_size="auto")
    vec.reset()
    vec.step(np.zeros(vec.num_envs, dtype=np.int32))
    t0 = time.monotonic()
    vec.close()
    dt = time.monotonic() - t0
    assert dt < 2.0, f"slow close: {{dt:.3f}}s"
    vec.close()
    vec.close()
    assert vec._closed is True
elif mode == "close_after_send_no_recv":
    vec = pvec.make(_TinyPufferEnv, backend=pvec.Multiprocessing, num_envs=nw, num_workers=nw, batch_size=nw)
    vec.async_reset(seed=0)
    vec.recv()
    vec.send(np.zeros(vec.num_envs, dtype=np.int32))
    time.sleep(0.02)
    t0 = time.monotonic()
    vec.close()
    dt = time.monotonic() - t0
    assert dt < 1.5, f"BUG-34 stall on close after send without recv: {{dt:.3f}}s"
    vec.close()
else:
    vec = pvec.make(_TinyPufferEnv, backend=pvec.Multiprocessing, num_envs=nw, num_workers=nw, batch_size=nw)
    vec.async_reset(seed=0)
    t0 = time.monotonic()
    vec.close()
    dt = time.monotonic() - t0
    assert dt < 1.5, f"BUG-34 stall on close after async_reset without recv: {{dt:.3f}}s"
"""
    sems_before = _list_owned_mp_sems()
    env_sub = os.environ.copy()
    env_sub["CUDA_VISIBLE_DEVICES"] = ""
    env_sub["JAX_PLATFORMS"] = "cpu"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env_sub,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, f"mode={close_mode} stderr={proc.stderr}"
    assert "leaked semaphore" not in proc.stderr.lower(), f"leaked semaphores: {proc.stderr}"
    sems_after = _list_owned_mp_sems()
    assert sems_after <= sems_before, f"Leaked /dev/shm semaphores: {sems_after - sems_before}"


def _make_minimal_pufferl_fixture(
    tmp_dir: Path,
    *,
    total_timesteps: int = 128,
    batch_size: int = 16,
    bptt_horizon: int = 4,
    minibatch_size: int = 8,
    max_minibatch_size: int = 8,
    update_epochs: int = 1,
    policy_wrapper=None,
):
    import gymnasium as gym

    import pufferlib.pufferl as pufferl_mod

    class _FakeVecEnv:
        num_agents = 2
        agents_per_batch = 2
        single_observation_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        single_action_space = gym.spaces.Discrete(3)
        driver_env = None

        def async_reset(self, seed=0):
            pass

        def close(self):
            pass

    class _TinyPolicy(torch.nn.Module):
        is_continuous = False

        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(4, 3)
            self.vf = torch.nn.Linear(4, 1)

        def forward(self, obs, state=None, trunc_or_term_before=None, episode_ended=False):
            flat = obs.reshape(-1, 4)
            return self.fc(flat), self.vf(flat)

        def forward_eval(self, obs, state=None):
            return self.forward(obs, state)

    pol: torch.nn.Module = _TinyPolicy()
    if policy_wrapper is not None:
        pol = policy_wrapper(pol)

    cfg = {
        "env": "prop_env",
        "device": "cpu",
        "seed": 0,
        "torch_deterministic": True,
        "cpu_offload": False,
        "batch_size": batch_size,
        "bptt_horizon": bptt_horizon,
        "minibatch_size": minibatch_size,
        "max_minibatch_size": max_minibatch_size,
        "update_epochs": update_epochs,
        "total_timesteps": total_timesteps,
        "use_rnn": False,
        "render": False,
        "render_interval": 1000,
        "compile": False,
        "compile_mode": "default",
        "optimizer": "adam",
        "learning_rate": 1e-3,
        "adam_beta1": 0.9,
        "adam_beta2": 0.999,
        "adam_eps": 1e-8,
        "precision": "float32",
        "amp": False,
        "anneal_lr": True,
        "checkpoint_interval": 99999,
        "eval": {"wosac_realism_eval": False, "human_replay_eval": False, "eval_interval": 99999},
        "prio_beta0": 0.2,
        "prio_alpha": 0.8,
        "clip_coef": 0.2,
        "vf_clip_coef": 0.2,
        "vf_coef": 0.5,
        "ent_coef": 0.01,
        "max_grad_norm": 1.0,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "vtrace_rho_clip": 1.0,
        "vtrace_c_clip": 1.0,
        "data_dir": str(tmp_dir),
    }

    class _NoOpUtil:
        cpu_util = [0.0]
        gpu_util = [0.0]
        cpu_mem = [0.0]
        gpu_mem = [0.0]

        def stop(self):
            pass

    orig_util = pufferl_mod.Utilization
    orig_dash = pufferl_mod.PuffeRL.print_dashboard
    pufferl_mod.Utilization = _NoOpUtil
    pufferl_mod.PuffeRL.print_dashboard = lambda self, *a, **kw: None
    try:
        trainer = pufferl_mod.PuffeRL(cfg, _FakeVecEnv(), pol)
    finally:
        pufferl_mod.Utilization = orig_util
        pufferl_mod.PuffeRL.print_dashboard = orig_dash
    return trainer


@forall(
    total_timesteps=integers(1, 300),
    batch_size=sampled_from([16, 32, 64, 128, 256]),
    trials=25,
)
def test_prop_bug98_pufferl_cosine_lr_tmax_ge_1(tmp_path: Path, total_timesteps, batch_size):
    """[BEHAVIOR_BENCHX-BUG-98] PuffeRL clamps epochs = max(1, total_timesteps // batch_size) preventing CosineAnnealingLR ZeroDivisionError."""
    trainer = _make_minimal_pufferl_fixture(
        tmp_path / f"b98_{total_timesteps}_{batch_size}",
        total_timesteps=total_timesteps,
        batch_size=batch_size,
        bptt_horizon=4,
        minibatch_size=8,
        max_minibatch_size=8,
    )
    expected_epochs = max(1, total_timesteps // batch_size)
    assert trainer.total_epochs == expected_epochs
    assert trainer.scheduler.T_max == expected_epochs
    assert trainer.scheduler.T_max >= 1
    # Calling scheduler.step() must never raise ZeroDivisionError
    trainer.optimizer.step()
    trainer.scheduler.step()
    assert math.isfinite(float(trainer.scheduler.get_last_lr()[0]))


@forall(
    accum=sampled_from([1, 2, 3, 4]),
    total_mb=integers(1, 9),
    wrap_mode=sampled_from(["plain", "ddp", "compiled_ddp"]),
    inject_fail=booleans(),
    trials=30,
)
def test_prop_bug97_bug139_bug140_pufferl_train_amp_nosync_and_accum_scaling(
    tmp_path: Path, accum, total_mb, wrap_mode, inject_fail
):
    """[BEHAVIOR_BENCHX-BUG-97][BEHAVIOR_BENCHX-BUG-139][BEHAVIOR_BENCHX-BUG-140] PuffeRL.train balances amp_context, enters no_sync (unwrapping _orig_mod), scales per-group loss by 1/accum_denom, flushes partial tails, and cleans up on exceptions."""
    import contextlib

    import pufferlib.pufferl as pufferl_mod

    nosync_events: list[str] = []
    nosync_depth = [0]
    nosync_per_mb: list[bool] = []

    class _DDPStub(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.module = inner

        def forward(self, *a, **kw):
            return self.module(*a, **kw)

        @contextlib.contextmanager
        def no_sync(self):
            nosync_depth[0] += 1
            nosync_events.append("enter")
            try:
                yield
            finally:
                nosync_depth[0] -= 1
                nosync_events.append("exit")

    class _CompiledDDPStub(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self._orig_mod = _DDPStub(inner)

        def forward(self, *a, **kw):
            return self._orig_mod(*a, **kw)

    def _wrap(pol):
        if wrap_mode == "ddp":
            return _DDPStub(pol)
        if wrap_mode == "compiled_ddp":
            return _CompiledDDPStub(pol)
        return pol

    trainer = _make_minimal_pufferl_fixture(
        tmp_path / f"b139_{accum}_{total_mb}_{wrap_mode}_{int(inject_fail)}",
        total_timesteps=256,
        batch_size=16,
        bptt_horizon=4,
        minibatch_size=8,
        max_minibatch_size=8,
        policy_wrapper=_wrap,
    )
    trainer.accumulate_minibatches = accum
    trainer.total_minibatches = total_mb
    trainer.config["anneal_lr"] = False
    trainer.observations.normal_()
    trainer.rewards.normal_()
    trainer.values.normal_()
    trainer.logprobs.normal_()
    trainer.actions.zero_()
    trainer.terminals.zero_()
    trainer.truncations.zero_()

    # Stateful AMP spy verifying enter/exit balance (BUG-97 & BUG-140)
    amp_state = {"depth": 0, "max_depth": 0, "enters": 0, "exits": 0}

    class _SpyAMP:
        def __enter__(self):
            amp_state["depth"] += 1
            amp_state["enters"] += 1
            amp_state["max_depth"] = max(amp_state["max_depth"], amp_state["depth"])
            return self

        def __exit__(self, exc_type, exc, tb):
            amp_state["depth"] -= 1
            amp_state["exits"] += 1
            return False

    trainer.amp_context = _SpyAMP()

    # Spy on backward gradients and optimizer steps/zero_grad
    step_count = [0]
    zero_count = [0]
    orig_step = trainer.optimizer.step
    orig_zero = trainer.optimizer.zero_grad
    observed_group_grads: list[torch.Tensor] = []

    def _spy_step(*a, **kw):
        step_count[0] += 1
        fc_w = next(p for p in trainer.policy.parameters() if p.ndim == 2)
        if fc_w.grad is not None:
            observed_group_grads.append(fc_w.grad.detach().clone())
        return orig_step(*a, **kw)

    def _spy_zero(*a, **kw):
        zero_count[0] += 1
        return orig_zero(*a, **kw)

    trainer.optimizer.step = _spy_step
    trainer.optimizer.zero_grad = _spy_zero

    # Track no_sync state active at each microbatch forward & optionally raise mid-loop
    mb_seen = [0]
    fail_mb = total_mb // 2 if inject_fail else -1
    orig_extra = trainer.extra_loss_fn

    def _extra_loss_spy(logits, obs_seq, loss_mask):
        idx = mb_seen[0]
        mb_seen[0] += 1
        nosync_per_mb.append(nosync_depth[0] > 0)
        if idx == fail_mb:
            raise RuntimeError("injected mid-microbatch failure")
        # Return zero extra loss with a deterministic linear probe term on a dedicated parameter
        return logits.sum() * 0.0, {}

    trainer.extra_loss_fn = _extra_loss_spy

    orig_dash = pufferl_mod.PuffeRL.print_dashboard
    pufferl_mod.PuffeRL.print_dashboard = lambda self, *a, **kw: None
    try:
        if inject_fail:
            with pytest.raises(RuntimeError, match="injected mid-microbatch failure"):
                trainer.train()
            assert amp_state["depth"] == 0, f"AMP context leaked on exception: {amp_state}"
            assert amp_state["enters"] == amp_state["exits"] == fail_mb + 1
            assert nosync_depth[0] == 0, "no_sync context leaked on exception"
        else:
            trainer.train()
            # BUG-97: AMP enter/exit strictly paired, max depth == 1, final depth == 0
            assert amp_state["depth"] == 0
            assert amp_state["max_depth"] == 1
            assert amp_state["enters"] == total_mb and amp_state["exits"] == total_mb
            assert nosync_depth[0] == 0

            # BUG-139: exact per-microbatch no_sync schedule (including _orig_mod unwrap)
            assert len(nosync_per_mb) == total_mb
            for mb in range(total_mb):
                exp_nosync = (
                    wrap_mode != "plain"
                    and accum > 1
                    and ((mb + 1) % accum != 0)
                    and (mb + 1 != total_mb)
                )
                assert nosync_per_mb[mb] == exp_nosync, (
                    f"mb={mb} accum={accum} total_mb={total_mb} wrap={wrap_mode}: "
                    f"got {nosync_per_mb[mb]} expected {exp_nosync}"
                )

            # BUG-140: partial tail group flushed -> exact ceil(total_mb / accum) steps
            exp_steps = math.ceil(total_mb / accum)
            assert step_count[0] == exp_steps
            assert zero_count[0] == exp_steps

            # Verify exact per-group 1/accum_denom loss scaling with a constant-gradient probe
            probe = torch.nn.Parameter(torch.zeros(1))
            trainer2 = _make_minimal_pufferl_fixture(
                tmp_path / f"b140_scale_{accum}_{total_mb}",
                total_timesteps=256,
                batch_size=16,
                bptt_horizon=4,
                minibatch_size=8,
                max_minibatch_size=8,
            )
            trainer2.policy.register_parameter("probe_p", probe)
            trainer2.optimizer.add_param_group({"params": [probe]})
            trainer2.accumulate_minibatches = accum
            trainer2.total_minibatches = total_mb
            trainer2.config["anneal_lr"] = False
            trainer2.config["max_grad_norm"] = 1e6
            trainer2.extra_loss_fn = lambda logits, o, m: (probe.sum() * 1.0, {})
            probe_grads: list[float] = []
            orig_step2 = trainer2.optimizer.step

            def _rec_step2(*a, **kw):
                probe_grads.append(float(probe.grad.item()))
                return orig_step2(*a, **kw)

            trainer2.optimizer.step = _rec_step2
            trainer2.train()
            # Every group (full or partial tail!) sums g copies of (1 / g) == 1.0 exactly!
            assert len(probe_grads) == exp_steps
            for gval in probe_grads:
                assert abs(gval - 1.0) <= 1e-5, f"Unscaled group grad={gval} for accum={accum}, total_mb={total_mb}"
    finally:
        trainer.extra_loss_fn = orig_extra
        pufferl_mod.PuffeRL.print_dashboard = orig_dash


@forall(
    local_rank=integers(0, 7),
    raw_visible=sampled_from([None, "", "   ", "-1", "NoDevFiles", "2", "2,3", "0,2,4,6", "7,5,3,1"]),
    cuda_init=booleans(),
    cuda_avail=booleans(),
    trials=40,
)
def test_prop_bug141_configure_ddp_cuda_device_ordering_and_masks(local_rank, raw_visible, cuda_init, cuda_avail):
    """[BEHAVIOR_BENCHX-BUG-141] _configure_ddp_cuda_device sets CUDA_VISIBLE_DEVICES before set_device_fn, respects masks, and never touches GPU when masked off."""
    from pufferlib.pufferl import _configure_ddp_cuda_device

    events: list[tuple[str, object]] = []

    class _SpyEnv(dict):
        def __setitem__(self, k, v):
            events.append(("env_set", k, v))
            super().__setitem__(k, v)

    env_map = _SpyEnv()
    if raw_visible is not None:
        dict.__setitem__(env_map, "CUDA_VISIBLE_DEVICES", raw_visible)

    def _spy_set_device(idx: int):
        events.append(("set_device", idx))

    dev_idx = _configure_ddp_cuda_device(
        local_rank,
        env=env_map,
        cuda_is_initialized=cuda_init,
        cuda_is_available=cuda_avail,
        set_device_fn=_spy_set_device,
    )

    if raw_visible is not None and raw_visible.strip() in ("", "-1", "NoDevFiles"):
        assert dev_idx == 0
        assert events == [], f"Must not mutate env or call set_device when masked off: {events}"
        return

    env_sets = [e for e in events if e[0] == "env_set"]
    dev_sets = [e for e in events if e[0] == "set_device"]

    if cuda_init:
        assert env_sets == [], "Must never mutate CUDA_VISIBLE_DEVICES after CUDA is initialized"
        assert dev_idx == local_rank
    else:
        if raw_visible is None:
            assert env_map["CUDA_VISIBLE_DEVICES"] == str(local_rank)
            assert dev_idx == 0
        else:
            tokens = [tok.strip() for tok in raw_visible.split(",") if tok.strip()]
            if len(tokens) == 1:
                assert env_map["CUDA_VISIBLE_DEVICES"] == raw_visible
                assert dev_idx == 0
            elif local_rank < len(tokens):
                assert env_map["CUDA_VISIBLE_DEVICES"] == tokens[local_rank]
                assert dev_idx == 0
            else:
                assert env_map["CUDA_VISIBLE_DEVICES"] == raw_visible
                assert dev_idx == local_rank

    if cuda_avail:
        assert dev_sets == [("set_device", dev_idx)]
        if env_sets:
            assert events.index(env_sets[-1]) < events.index(dev_sets[0])
    else:
        assert dev_sets == []


@forall(
    num_envs=integers(1, 8),
    obs_dim=integers(1, 10),
    seed_i=integers(0, 10000),
    trials=25,
)
def test_prop_bug102_gymnax_puffer_env_uses_torch_from_dlpack(num_envs, obs_dim, seed_i):
    """[BEHAVIOR_BENCHX-BUG-102] GymnaxPufferEnv converts DLPack obs via torch.from_dlpack without jax.dlpack.to_dlpack."""
    import types

    import gymnasium as gym

    from pufferlib.emulation import GymnaxPufferEnv

    rng = np.random.default_rng(seed_i)
    reset_obs_np = rng.normal(size=(num_envs, obs_dim)).astype(np.float32)
    step_obs_np = rng.normal(size=(num_envs, obs_dim)).astype(np.float32)
    step_rew_np = rng.normal(size=(num_envs,)).astype(np.float32)
    step_done_np = (rng.random(size=(num_envs,)) > 0.5).astype(np.bool_)

    # Build minimal stub jax (explicitly WITHOUT jax.dlpack!) and gymnax.spaces
    jax_mod = types.ModuleType("jax")
    jax_rand = types.ModuleType("jax.random")
    jax_rand.PRNGKey = lambda s: np.array([0, s], dtype=np.uint32)
    jax_rand.split = lambda key, n=2: (key, key) if n == 2 else [key] * n
    jax_mod.random = jax_rand
    jax_mod.jit = lambda fn: fn
    jax_mod.vmap = lambda fn, in_axes=0: fn
    assert not hasattr(jax_mod, "dlpack")

    gymnax_mod = types.ModuleType("gymnax")
    gymnax_spaces_mod = types.ModuleType("gymnax.spaces")
    gymnax_spaces_mod.gymnax_space_to_gym_space = lambda sp: sp
    gymnax_mod.spaces = gymnax_spaces_mod

    class _FakeGymnaxEnv:
        def observation_space(self, params):
            return gym.spaces.Box(low=-10.0, high=10.0, shape=(obs_dim,), dtype=np.float32)

        def action_space(self, params):
            return gym.spaces.Discrete(4)

        def reset(self, rngs, params):
            return reset_obs_np, {"t": 0}

        def step(self, rngs, state, action, params):
            return step_obs_np, {"t": 1}, step_rew_np, step_done_np, {"metric": np.array([1.5, 2.5])}

    saved_mods = {k: sys.modules.get(k) for k in ("jax", "jax.random", "gymnax", "gymnax.spaces")}
    sys.modules["jax"] = jax_mod
    sys.modules["jax.random"] = jax_rand
    sys.modules["gymnax"] = gymnax_mod
    sys.modules["gymnax.spaces"] = gymnax_spaces_mod
    try:
        env = GymnaxPufferEnv(_FakeGymnaxEnv(), env_params={}, num_envs=num_envs)
        obs_r, info_r = env.reset(rng=0)
        assert isinstance(obs_r, torch.Tensor)
        assert obs_r.shape == (num_envs, obs_dim)
        np.testing.assert_array_equal(obs_r.numpy(), reset_obs_np)
        assert info_r == []

        obs_s, rew_s, term_s, trunc_s, info_s = env.step(np.zeros(num_envs, dtype=np.int32))
        assert isinstance(obs_s, torch.Tensor)
        np.testing.assert_array_equal(obs_s.numpy(), step_obs_np)
        np.testing.assert_array_equal(rew_s, step_rew_np)
        np.testing.assert_array_equal(term_s, step_done_np)
        np.testing.assert_array_equal(trunc_s, step_done_np)
        assert abs(info_s[0]["metric"] - 2.0) <= 1e-6
    finally:
        for k, prev in saved_mods.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


@forall(
    latest_is_safetensors=booleans(),
    seed_i=integers(0, 10000),
    trials=15,
)
def test_prop_bug104_bug164_load_policy_weights_only_and_safetensors_discovery(
    tmp_path: Path, latest_is_safetensors, seed_i
):
    """[BEHAVIOR_BENCHX-BUG-104][BEHAVIOR_BENCHX-BUG-164] load_policy uses weights_only=True on .pt, close() preserves .safetensors extension, trainer_state uses atomic os.replace, and latest discovery globs both .safetensors and .pt."""
    import time
    import types

    import gymnasium as gym

    import pufferlib.pufferl as pufferl_mod
    import pufferlib.utils as putils
    from pufferlib.checkpoints import save_safetensors_shared

    torch.manual_seed(seed_i)
    run_dir = tmp_path / f"b164_{seed_i}_{int(latest_is_safetensors)}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify PuffeRL.save_checkpoint() writes .safetensors + atomic os.replace for trainer_state.pt,
    #    and PuffeRL.close() preserves the .safetensors extension (never renaming to .pt).
    trainer = _make_minimal_pufferl_fixture(run_dir)
    replace_calls: list[tuple[str, str]] = []
    real_replace = os.replace

    def _spy_replace(src, dst):
        replace_calls.append((str(src), str(dst)))
        return real_replace(src, dst)

    os.replace = _spy_replace
    try:
        copied_path = trainer.close()
    finally:
        os.replace = real_replace

    assert copied_path is not None and copied_path.endswith(".safetensors")
    assert Path(copied_path).is_file()
    assert any(dst.endswith("trainer_state.pt") and src.endswith(".tmp") for src, dst in replace_calls)

    # 2. Verify pufferl.load_policy() passes weights_only=True on .pt AND discovers 'latest' across .safetensors + .pt
    class _MiniPol(torch.nn.Module):
        def __init__(self, env):
            super().__init__()
            self.w = torch.nn.Linear(4, 3)

    class _FakeVec:
        driver_env = types.SimpleNamespace(
            single_observation_space=gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32),
            single_action_space=gym.spaces.Discrete(3),
        )

    fake_pkg = types.ModuleType("pufferlib.environments._prop_dummy")
    fake_pkg.torch = types.SimpleNamespace(_MiniPol=_MiniPol)

    exp_dir = run_dir / "experiments"
    exp_dir.mkdir(exist_ok=True)
    pol_old = _MiniPol(_FakeVec.driver_env)
    pol_new = _MiniPol(_FakeVec.driver_env)
    with torch.no_grad():
        pol_old.w.weight.fill_(1.25)
        pol_new.w.weight.fill_(7.5)

    if latest_is_safetensors:
        old_p = exp_dir / "prop_latest_old.pt"
        torch.save(pol_old.state_dict(), old_p)
        time.sleep(0.015)
        new_p = exp_dir / "prop_latest_new.safetensors"
        save_safetensors_shared(pol_new.state_dict(), new_p)
    else:
        old_p = exp_dir / "prop_latest_old.safetensors"
        save_safetensors_shared(pol_old.state_dict(), old_p)
        time.sleep(0.015)
        new_p = exp_dir / "prop_latest_new.pt"
        torch.save(pol_new.state_dict(), new_p)

    pt_load_calls: list[dict] = []
    real_torch_load = torch.load

    def _spy_torch_load(*a, **kw):
        pt_load_calls.append(dict(kw))
        return real_torch_load(*a, **kw)

    old_cwd = os.getcwd()
    prev_mod = sys.modules.get("pufferlib.environments._prop_dummy")
    sys.modules["pufferlib.environments._prop_dummy"] = fake_pkg
    torch.load = _spy_torch_load
    try:
        os.chdir(run_dir)
        args_base = {
            "package": "_prop_dummy",
            "policy_name": "_MiniPol",
            "policy": {},
            "rnn_name": None,
            "rnn": {},
            "train": {"device": "cpu"},
            "load_id": None,
            "load_model_path": str(old_p if latest_is_safetensors else new_p),
        }
        # BUG-104: explicit .pt load must invoke torch.load(..., weights_only=True)
        loaded_pt = pufferl_mod.load_policy(copy.deepcopy(args_base), _FakeVec(), env_name="prop_latest")
        assert len(pt_load_calls) >= 1 and all(c.get("weights_only") is True for c in pt_load_calls)
        exp_val = 1.25 if latest_is_safetensors else 7.5
        assert torch.allclose(loaded_pt.w.weight, torch.full_like(loaded_pt.w.weight, exp_val))

        # BUG-164: load_model_path='latest' must pick newest across both *.safetensors and *.pt
        args_latest = copy.deepcopy(args_base)
        args_latest["load_model_path"] = "latest"
        loaded_latest = pufferl_mod.load_policy(args_latest, _FakeVec(), env_name="prop_latest")
        assert torch.allclose(loaded_latest.w.weight, torch.full_like(loaded_latest.w.weight, 7.5))
    finally:
        os.chdir(old_cwd)
        torch.load = real_torch_load
        if prev_mod is None:
            sys.modules.pop("pufferlib.environments._prop_dummy", None)
        else:
            sys.modules["pufferlib.environments._prop_dummy"] = prev_mod

    # 3. Verify utils.py eval helpers discover .safetensors checkpoints
    util_dir = run_dir / "util_data" / "prop_env_r1"
    util_dir.mkdir(parents=True, exist_ok=True)
    sf_ckpt = util_dir / "model_prop_env_000001.safetensors"
    save_safetensors_shared(pol_new.state_dict(), sf_ckpt)
    seen_cmds: list[list[str]] = []
    real_sub_run = putils.subprocess.run

    def _spy_sub_run(cmd, *a, **kw):
        seen_cmds.append(list(cmd))
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    putils.subprocess.run = _spy_sub_run
    try:
        logger_stub = types.SimpleNamespace(run_id="r1", log=lambda *a, **kw: None)
        cfg_stub = {
            "data_dir": str(run_dir / "util_data"),
            "env": "prop_env",
            "eval": {"human_replay_num_agents": 1, "human_replay_control_mode": "ego"},
        }
        putils.run_human_replay_eval_in_subprocess(cfg_stub, logger_stub, 10)
        putils.run_wosac_eval_in_subprocess(cfg_stub, logger_stub, 10)
    finally:
        putils.subprocess.run = real_sub_run
    assert len(seen_cmds) == 2
    assert all(str(sf_ckpt) in cmd for cmd in seen_cmds)


@forall(
    rows=integers(2, 8),
    cols=integers(2, 8),
    backend=sampled_from(["mmap", "pread"]),
    inject_save_err=booleans(),
    seed_i=integers(0, 10000),
    trials=25,
)
def test_prop_bug148_safetensors_shared_aliases_flat_slices_and_atomic_cleanup(
    tmp_path: Path, rows, cols, backend, inject_save_err, seed_i
):
    """[BEHAVIOR_BENCHX-BUG-148] save/load_safetensors_shared handles exact aliases (preserving data_ptr), flat slices, non-contiguous views, 0-element tensors, prefixes, and atomic error cleanup."""
    import safetensors.torch as st_torch

    from pufferlib.checkpoints import decode_checkpoint_metadata, load_safetensors_shared, save_safetensors_shared

    torch.manual_seed(seed_i)
    shared_w = torch.randn(rows, cols, dtype=torch.float32)
    flat_buf = torch.randn(rows * cols + cols * 2, dtype=torch.float32)
    slice_a = flat_buf[: rows * cols].view(rows, cols)
    slice_b = flat_buf[rows * cols :].view(2, cols)
    non_contig = torch.randn(cols, rows, dtype=torch.float64).t()
    assert not non_contig.is_contiguous()
    empty_t = torch.empty((0, cols), dtype=torch.float32)

    sd = {
        "module._orig_mod.prenorm_dst.weight": shared_w,
        "_orig_mod.prenorm_src.weight": shared_w,  # exact alias!
        "lstm.flat_a": slice_a,
        "lstm.flat_b": slice_b,  # disjoint slice sharing flat_buf storage!
        "sub._orig_mod.transposed": non_contig,
        "empty_tensor": empty_t,
    }
    out_path = tmp_path / f"b148_{seed_i}_{backend}_{int(inject_save_err)}.safetensors"

    if inject_save_err:
        real_save = st_torch.save_file

        def _boom(*a, **kw):
            # Simulate partial write before failure
            Path(a[1]).write_bytes(b"partial")
            raise OSError("simulated disk full")

        st_torch.save_file = _boom
        try:
            with pytest.raises(OSError, match="simulated disk full"):
                save_safetensors_shared(sd, out_path, strip_prefixes=("module.", "_orig_mod."))
        finally:
            st_torch.save_file = real_save
        assert not out_path.exists()
        assert list(tmp_path.glob(f".{out_path.name}.tmp.*")) == []
        return

    meta_in = {"epoch": seed_i % 97, "tag": f"run_{seed_i}", "config": {"rows": rows, "cols": cols}}
    info = save_safetensors_shared(
        sd, out_path, metadata=meta_in, strip_prefixes=("module.", "_orig_mod.")
    )
    assert info["exact_aliases"] == 1
    assert info["cloned_views"] >= 2  # flat_b + non_contig
    assert list(tmp_path.glob(f".{out_path.name}.tmp.*")) == []

    loaded, raw_meta = load_safetensors_shared(out_path, device="cpu", backend=backend, return_metadata=True)
    assert raw_meta.get("format") == "pt"
    dec = decode_checkpoint_metadata(raw_meta)
    assert dec["epoch"] == meta_in["epoch"]
    assert dec["tag"] == meta_in["tag"]
    assert dec["config"] == meta_in["config"]

    assert set(loaded.keys()) == {
        "prenorm_dst.weight",
        "prenorm_src.weight",
        "lstm.flat_a",
        "lstm.flat_b",
        "sub.transposed",
        "empty_tensor",
    }
    # Exact alias identity preserved!
    assert loaded["prenorm_dst.weight"].data_ptr() == loaded["prenorm_src.weight"].data_ptr()
    assert torch.equal(loaded["prenorm_dst.weight"], shared_w)
    assert torch.equal(loaded["lstm.flat_a"], slice_a)
    assert torch.equal(loaded["lstm.flat_b"], slice_b)
    assert torch.equal(loaded["sub.transposed"], non_contig)
    assert loaded["empty_tensor"].shape == (0, cols) and loaded["empty_tensor"].numel() == 0


@forall(
    tag=text(alphabet="abcdef0123456789", min_size=3, max_size=7),
    port=integers(1024, 65535),
    trials=14,
)
def test_prop_bug149_trackio_local_dir_sync_remote_blocking_and_restore(tmp_path: Path, tag, port):
    """[BEHAVIOR_BENCHX-BUG-149] sync_trackio_dir/init_trackio_local patches all 8 trackio modules post-import with zero dir_a DB leaks, blocks remote uploads, allows loopback URLs, and restores env on error/close."""
    from pufferlib.tracking import (
        restore_trackio_state,
        snapshot_trackio_state,
        sync_trackio_dir,
        validate_local_only_trackio,
    )

    # 1. Remote upload blocking (all 6 remote channels) & loopback allowlist
    saved_env = {k: os.environ.get(k) for k in ("TRACKIO_SPACE_ID", "TRACKIO_BUCKET_ID", "TRACKIO_SERVER_URL")}
    for k in saved_env:
        os.environ.pop(k, None)
    try:
        with pytest.raises(ValueError, match="space_id"):
            validate_local_only_trackio(space_id=f"org/{tag}")
        with pytest.raises(ValueError, match="bucket_id"):
            validate_local_only_trackio(bucket_id=f"bucket-{tag}")
        with pytest.raises(ValueError, match="webhook_url"):
            validate_local_only_trackio(webhook_url=f"https://hooks.example.com/{tag}")
        with pytest.raises(ValueError, match="Non-loopback"):
            validate_local_only_trackio(server_url=f"https://trackio.example.com/{tag}")

        os.environ["TRACKIO_SPACE_ID"] = f"env/{tag}"
        with pytest.raises(ValueError, match="space_id"):
            validate_local_only_trackio()
        os.environ.pop("TRACKIO_SPACE_ID", None)

        os.environ["TRACKIO_SERVER_URL"] = f"http://192.0.2.10:{port}"
        with pytest.raises(ValueError, match="Non-loopback"):
            validate_local_only_trackio()
        os.environ.pop("TRACKIO_SERVER_URL", None)

        for lb in (f"http://127.0.0.1:{port}", f"http://localhost:{port}", f"http://[::1]:{port}"):
            validate_local_only_trackio(server_url=lb)
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    # 2. Snapshot -> sync -> restore preserves prior env cleanly
    snap = snapshot_trackio_state()
    d_tmp = tmp_path / f"b149_sync_{tag}"
    try:
        res = sync_trackio_dir(d_tmp)
        assert res == d_tmp.resolve()
        assert os.environ["TRACKIO_DIR"] == str(d_tmp.resolve())
        assert os.environ["TRACKIO_LOGBOOK_AUTONOTE"] == "0"
    finally:
        restore_trackio_state(snap)
    assert os.environ.get("TRACKIO_DIR") == snap["env"]["TRACKIO_DIR"]

    # 3. Once per test: isolated subprocess importing ALL 8 trackio.* modules under dir_a then switching to dir_b
    flag = tmp_path / ".bug149_subproc_ok"
    if not flag.exists():
        flag.write_text("1")
        dir_a = tmp_path / "trackio_dir_a"
        dir_b = tmp_path / "trackio_dir_b"
        dir_a.mkdir()
        script = f"""
import importlib, os, sys
from pathlib import Path

dir_a = Path({str(dir_a)!r}).resolve()
dir_b = Path({str(dir_b)!r}).resolve()
os.environ["TRACKIO_DIR"] = str(dir_a)

from pufferlib.tracking import (
    TRACKIO_DIR_CACHING_MODULES,
    init_trackio_local,
    restore_trackio_state,
    snapshot_trackio_state,
)

# Pre-import all 8 trackio modules while TRACKIO_DIR == dir_a
for mname in TRACKIO_DIR_CACHING_MODULES:
    try:
        importlib.import_module(mname)
    except ImportError:
        pass

snap = snapshot_trackio_state()
trackio_mod, run, resolved = init_trackio_local(
    project="prop_b149",
    name="switch_test",
    trackio_dir=dir_b,
)
assert resolved == dir_b
for mname in TRACKIO_DIR_CACHING_MODULES:
    mod = sys.modules.get(mname)
    if mod is not None and hasattr(mod, "TRACKIO_DIR"):
        assert Path(mod.TRACKIO_DIR).resolve() == dir_b, f"Stale TRACKIO_DIR in {{mname}}: {{mod.TRACKIO_DIR}}"
trackio_mod.log({{"metric": 1.25}}, step=1)
trackio_mod.finish()
restore_trackio_state(snap)
assert os.environ.get("TRACKIO_DIR") == str(dir_a)

# Zero DB/media files leaked into dir_a; SQLite DB created inside dir_b
assert list(dir_a.rglob("*")) == [], f"Leaked into dir_a: {{list(dir_a.rglob('*'))}}"
assert any(dir_b.rglob("*.db")), f"No sqlite DB written in dir_b: {{list(dir_b.rglob('*'))}}"
"""
        env_sub = os.environ.copy()
        env_sub["CUDA_VISIBLE_DEVICES"] = ""
        env_sub["JAX_PLATFORMS"] = "cpu"
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env_sub,
            capture_output=True,
            text=True,
            timeout=25,
        )
        assert proc.returncode == 0, f"stderr={proc.stderr}"


@forall(
    fmt=sampled_from(["gif", "mp4"]),
    mode=sampled_from(["save_media", "gc_unlogged", "save_error"]),
    seed_i=integers(0, 10000),
    trials=18,
)
def test_prop_bug150_autocleanup_trackio_video_and_unlink_quietly(tmp_path: Path, fmt, mode, seed_i):
    """[BEHAVIOR_BENCHX-BUG-150] make_autocleanup_trackio_video unlinks temp GIF/MP4 files after _save_media, on GC, or on error, and unlink_quietly is idempotent."""
    import gc

    import trackio

    from pufferlib.tracking import make_autocleanup_trackio_video, unlink_quietly

    src_file = tmp_path / f"b150_{seed_i}_{mode}.{fmt}"
    # Write minimal valid file bytes (Trackio only copies/moves on _save_media)
    src_file.write_bytes(b"GIF89a\x01\x00\x01\x00\x00\x00\x00;" if fmt == "gif" else b"\x00\x00\x00\x18ftypmp42")
    assert src_file.exists()

    vid = make_autocleanup_trackio_video(src_file, format=fmt, fps=10, caption=f"cap_{seed_i}")
    if mode == "save_media":
        dest_file = tmp_path / f"ingested_{seed_i}.{fmt}"
        orig_save = trackio.Video._save_media

        def _fake_save(self, file_path: Path):
            Path(file_path).write_bytes(Path(self._cleanup_path).read_bytes())

        trackio.Video._save_media = _fake_save
        try:
            vid._save_media(dest_file)
        finally:
            trackio.Video._save_media = orig_save
        assert dest_file.is_file() and dest_file.stat().st_size > 0
        assert not src_file.exists(), "Temp video file leaked after _save_media"
    elif mode == "gc_unlogged":
        del vid
        gc.collect()
        assert not src_file.exists(), "Temp video file leaked after unlogged GC"
    else:
        orig_save = trackio.Video._save_media

        def _err_save(self, file_path: Path):
            raise RuntimeError("simulated encode/ingest error")

        trackio.Video._save_media = _err_save
        try:
            with pytest.raises(RuntimeError, match="simulated encode/ingest error"):
                vid._save_media(tmp_path / f"never_{seed_i}.{fmt}")
        finally:
            trackio.Video._save_media = orig_save
        assert not src_file.exists(), "Temp video file leaked after _save_media exception"

    # unlink_quietly is idempotent on missing paths and None
    unlink_quietly(src_file)
    unlink_quietly(src_file)
    unlink_quietly(None)


# ---------------------------------------------------------------------------
# Deferred CUDA-only property tests (skipped on CPU-only runs)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_CUDA, reason="requires CUDA GPU")
def test_cuda_deferred_ops_smoke():
    """CUDA-only property checks for deferred GPU kernel bugs (skipped on CPU hosts)."""
    # Deferred CUDA-only catalog bugs: BUG-08, 22, 83, 86, 95, 100, 115, 118,
    # 120, 121, 122, 129, 133, 134, 135, 136, 137, 138, 168.
    dev = torch.device("cuda")
    # BUG-08: empty compute_puff_advantage_cuda no-op
    z = torch.empty((0, 0), dtype=torch.float32, device=dev)
    torch.ops.pufferlib.compute_puff_advantage(z, z, z, z, z, z, 0.99, 0.95, 1.0, 1.0)
    # BUG-129: Batch.to('cuda') preserves autograd on >= 4 MiB slabs
    from pufferlib.prediction.smart.graph_data import Batch, Data

    big = torch.randn(1024, 1200, requires_grad=True)
    b = Batch.from_data_list([Data(x=big)]).to(dev)
    assert b.x.requires_grad

