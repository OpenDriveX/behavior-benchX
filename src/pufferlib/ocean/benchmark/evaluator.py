# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0
#
# This source code is derived from PufferDrive V2.0
# (https://github.com/Emerge-Lab/PufferDrive/)
# Copyright (c) 2026 PufferDrive, licensed under the MIT license.

"""WOSAC evaluation class for PufferDrive."""

import configparser
import multiprocessing as mp
import os
import sys
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import pufferlib
from pufferlib.hardware import is_auto, resolve_device, resolve_num_workers, resolve_wosac_metric_workers
from pufferlib.ocean.benchmark import estimators, metrics


_WOSAC_WORKER_THREAD_ENV_KEYS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def shard_wosac_inputs_by_scenario(
    ground_truth_trajectories: Dict,
    simulated_trajectories: Dict,
    agent_state: Dict,
    road_edge_polylines: Dict,
    num_shards: int,
) -> list[tuple[Dict, Dict, Dict, Dict]]:
    """Partition WOSAC inputs into disjoint shards grouped strictly by ``scenario_id`` (``unique_map_id``).

    Guarantees that all agents (both evaluated and non-evaluated obstacles) and
    all road-edge polylines sharing the same ``scenario_id`` stay together in
    the exact same shard, preserving bit-exact WOSAC interaction, map, and
    log-likelihood aggregation invariance.
    """
    n_req = max(1, int(num_shards))
    eval_mask = np.asarray(ground_truth_trajectories["id"])[:, 0] >= 0
    sids_flat = np.asarray(ground_truth_trajectories["scenario_id"]).reshape(-1)
    active_sids = np.unique(sids_flat[eval_mask])
    n_shards = max(1, min(n_req, int(active_sids.size)))
    if n_shards <= 1:
        return [(ground_truth_trajectories, simulated_trajectories, agent_state, road_edge_polylines)]

    num_agents = int(sids_flat.size)
    ag_order = np.argsort(sids_flat, kind="stable")
    ag_sorted = sids_flat[ag_order]
    ag_splits = np.flatnonzero(ag_sorted[1:] != ag_sorted[:-1]) + 1
    ag_starts = np.concatenate(([0], ag_splits))
    ag_ends = np.concatenate((ag_splits, [num_agents]))
    sid_to_agents = {int(ag_sorted[s]): ag_order[s:e] for s, e in zip(ag_starts, ag_ends) if e > s}

    re_lengths = np.asarray(road_edge_polylines["lengths"])
    re_sids = np.asarray(road_edge_polylines["scenario_id"])
    re_x = np.asarray(road_edge_polylines["x"])
    re_y = np.asarray(road_edge_polylines["y"])
    poly_bounds = np.cumsum(np.concatenate(([0], re_lengths)))
    if re_sids.size > 0:
        pl_order = np.argsort(re_sids, kind="stable")
        pl_sorted = re_sids[pl_order]
        pl_splits = np.flatnonzero(pl_sorted[1:] != pl_sorted[:-1]) + 1
        pl_starts = np.concatenate(([0], pl_splits))
        pl_ends = np.concatenate((pl_splits, [re_sids.size]))
        sid_to_polys = {int(pl_sorted[s]): pl_order[s:e] for s, e in zip(pl_starts, pl_ends) if e > s}
    else:
        sid_to_polys = {}

    # Deterministic LPT load balancing over complete scenario_id groups (weight ~ A^2 for pairwise interaction)
    sid_list = [int(s) for s in active_sids]
    sid_list.sort(key=lambda sid: (-(sid_to_agents[sid].size ** 2), sid))
    shard_bins: list[list[int]] = [[] for _ in range(n_shards)]
    shard_loads = [0] * n_shards
    for sid in sid_list:
        target_bin = min(range(n_shards), key=lambda b: (shard_loads[b], b))
        shard_bins[target_bin].append(sid)
        shard_loads[target_bin] += sid_to_agents[sid].size ** 2

    shards: list[tuple[Dict, Dict, Dict, Dict]] = []
    for bin_sids in shard_bins:
        if not bin_sids:
            continue
        bin_sids.sort()
        ag_idx = np.sort(np.concatenate([sid_to_agents[sid] for sid in bin_sids]))

        shard_gt = {
            k: (
                np.ascontiguousarray(v[ag_idx])
                if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == num_agents
                else v
            )
            for k, v in ground_truth_trajectories.items()
        }
        shard_sim = {
            k: (
                np.ascontiguousarray(v[ag_idx])
                if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == num_agents
                else v
            )
            for k, v in simulated_trajectories.items()
        }
        shard_state = {
            k: (
                np.ascontiguousarray(v[ag_idx])
                if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == num_agents
                else v
            )
            for k, v in agent_state.items()
        }

        poly_lists = [sid_to_polys[sid] for sid in bin_sids if sid in sid_to_polys]
        if poly_lists:
            pl_idx = np.sort(np.concatenate(poly_lists))
            s_lengths = np.ascontiguousarray(re_lengths[pl_idx])
            s_sids = np.ascontiguousarray(re_sids[pl_idx])
            if pl_idx.size > 0 and (pl_idx[-1] - pl_idx[0] + 1 == pl_idx.size) and (
                pl_idx.size == 1 or np.all(np.diff(pl_idx) == 1)
            ):
                p0 = int(poly_bounds[pl_idx[0]])
                p1 = int(poly_bounds[pl_idx[-1] + 1])
                s_x = np.ascontiguousarray(re_x[p0:p1])
                s_y = np.ascontiguousarray(re_y[p0:p1])
            else:
                s_x = np.ascontiguousarray(
                    np.concatenate([re_x[poly_bounds[i] : poly_bounds[i + 1]] for i in pl_idx])
                )
                s_y = np.ascontiguousarray(
                    np.concatenate([re_y[poly_bounds[i] : poly_bounds[i + 1]] for i in pl_idx])
                )
            shard_re = {"x": s_x, "y": s_y, "lengths": s_lengths, "scenario_id": s_sids}
        else:
            shard_re = {
                "x": np.empty(0, dtype=re_x.dtype),
                "y": np.empty(0, dtype=re_y.dtype),
                "lengths": np.empty(0, dtype=re_lengths.dtype),
                "scenario_id": np.empty(0, dtype=re_sids.dtype),
            }
        shards.append((shard_gt, shard_sim, shard_state, shard_re))

    return shards


def _wosac_metrics_worker_init() -> None:
    """Configure spawned WOSAC worker with single-threaded OpenMP/PyTorch."""
    for key in _WOSAC_WORKER_THREAD_ENV_KEYS:
        os.environ[key] = "1"
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            torch_mod.set_num_threads(1)
        except Exception:
            pass


def _wosac_metrics_worker_run(payload):
    """Compute per-scenario WOSAC DataFrame for one unique_map_id-grouped shard."""
    worker_cfg, shard_gt, shard_sim, shard_state, shard_re = payload
    ev = WOSACEvaluator(worker_cfg)
    return ev._compute_metrics_scene_df(shard_gt, shard_sim, shard_state, shard_re)


_METRIC_FIELD_NAMES = [
    "linear_speed",
    "linear_acceleration",
    "angular_speed",
    "angular_acceleration",
    "distance_to_nearest_object",
    "time_to_collision",
    "collision_indication",
    "distance_to_road_edge",
    "offroad_indication",
]

_WOSAC_BATCH_CPU_OPS_LOADED = False
_WOSAC_BATCH_CPU_OPS = None
_WOSAC_HIST_REDUCE_CPU_OP = None
_WOSAC_BATCH_CUDA_OPS_LOADED = False
_WOSAC_BATCH_CUDA_OPS = None


def _unwrap_rollout_array(arr: np.ndarray, dtype=None) -> tuple[np.ndarray, bool]:
    """Collapse stride-0 broadcast rollout views (N, R, T) -> contiguous writable (N, 1, T) in O(1)."""
    a = np.asarray(arr)
    if a.ndim == 3 and a.shape[1] > 1 and a.strides[1] == 0:
        a1 = a[:, :1, :]
        base = a1.base
        if (
            not a1.flags.writeable
            and isinstance(base, np.ndarray)
            and base.shape == a1.shape
            and base.dtype == a1.dtype
            and (dtype is None or base.dtype == np.dtype(dtype))
            and base.flags.c_contiguous
            and base.flags.writeable
            and a1.flags.c_contiguous
            and a1.__array_interface__["data"][0] == base.__array_interface__["data"][0]
            and all(
                s1 == s2
                for sh, s1, s2 in zip(a1.shape, a1.strides, base.strides)
                if sh > 1
            )
        ):
            return base, True
        if (
            (dtype is None or a1.dtype == np.dtype(dtype))
            and a1.flags.c_contiguous
            and a1.flags.writeable
        ):
            return a1, True
        return np.array(a1, dtype=dtype, copy=True, order="C"), True
    if (
        (dtype is None or a.dtype == np.dtype(dtype))
        and a.flags.c_contiguous
        and a.flags.writeable
    ):
        return a, False
    return np.ascontiguousarray(a, dtype=dtype), False


_SCENE_METRIC_COL_ORDER = (
    "ade",
    "min_ade",
    "num_collisions_sim",
    "num_collisions_ref",
    "num_offroad_sim",
    "num_offroad_ref",
    "likelihood_linear_speed",
    "likelihood_linear_acceleration",
    "likelihood_angular_speed",
    "likelihood_angular_acceleration",
    "likelihood_distance_to_nearest_object",
    "likelihood_time_to_collision",
    "likelihood_collision_indication",
    "likelihood_distance_to_road_edge",
    "likelihood_offroad_indication",
)


def _aggregate_scene_level_df(
    eval_unique_sids: np.ndarray,
    ev_order: np.ndarray,
    scen_ev_starts: np.ndarray,
    scen_ev_ends: np.ndarray,
    col_arrays: Dict[str, np.ndarray],
    metrics_config: configparser.ConfigParser,
    index_dtype=None,
) -> pd.DataFrame:
    """Fast NaN-safe scenario-level aggregation matching Pandas groupby('scenario_id').mean()."""
    group_sizes = (scen_ev_ends - scen_ev_starts).astype(np.int64, copy=False)
    group_sizes_f64 = group_sizes.astype(np.float64, copy=False)
    out_cols: Dict[str, np.ndarray] = {"num_agents": group_sizes}

    for col in _SCENE_METRIC_COL_ORDER:
        vals = np.asarray(col_arrays[col], dtype=np.float64).reshape(-1)[ev_order]
        if np.isnan(vals).any():
            fin = ~np.isnan(vals)
            sums = np.add.reduceat(np.where(fin, vals, 0.0), scen_ev_starts)
            cnts = np.add.reduceat(fin.astype(np.int64), scen_ev_starts)
            safe_cnts = np.where(cnts > 0, cnts, 1).astype(np.float64)
            means = np.where(cnts > 0, sums / safe_cnts, np.nan)
        else:
            means = np.add.reduceat(vals, scen_ev_starts) / group_sizes_f64
        if col.startswith("likelihood_"):
            means = np.exp(means)
        out_cols[col] = means

    meta_score = np.zeros(eval_unique_sids.size, dtype=np.float64)
    for field_name in _METRIC_FIELD_NAMES:
        weight = metrics_config.getfloat(field_name, "metametric_weight")
        meta_score += weight * out_cols["likelihood_" + field_name]
    out_cols["realism_meta_score"] = meta_score

    idx_vals = eval_unique_sids.astype(index_dtype, copy=False) if index_dtype is not None else eval_unique_sids
    return pd.DataFrame(out_cols, index=pd.Index(idx_vals, name="scenario_id"))


def _get_wosac_batch_cuda_ops():
    """Return tuple of fused CUDA WOSAC batch ops (plus CPU pack/hist helpers), or None if unavailable."""
    global _WOSAC_BATCH_CUDA_OPS_LOADED, _WOSAC_BATCH_CUDA_OPS
    if not _WOSAC_BATCH_CUDA_OPS_LOADED:
        _WOSAC_BATCH_CUDA_OPS_LOADED = True
        try:
            import pufferlib._C  # noqa: F401

            cpu_ops = _get_wosac_batch_cpu_ops()
            if cpu_ops is not None and torch.cuda.is_available():
                pack_op = getattr(torch.ops.pufferlib, "wosac_pack_road_segments_cpu", None)
                inter_cu = getattr(torch.ops.pufferlib, "wosac_interaction_batch_cuda", None)
                map_cu = getattr(torch.ops.pufferlib, "wosac_map_batch_cuda", None)
                reduce_cu = getattr(torch.ops.pufferlib, "wosac_kin_disp_hist_reduce_cuda", None)
                h2d_cu = getattr(torch.ops.pufferlib, "wosac_h2d_copy_cuda", None)
                if pack_op is not None and inter_cu is not None and map_cu is not None:
                    _WOSAC_BATCH_CUDA_OPS = (*cpu_ops, pack_op, inter_cu, map_cu, reduce_cu, h2d_cu)
        except (ImportError, AttributeError):
            _WOSAC_BATCH_CUDA_OPS = None
    return _WOSAC_BATCH_CUDA_OPS


def _get_wosac_batch_cpu_ops():
    """Return tuple of in-process multi-threaded C++ WOSAC batch ops, or None if unavailable."""
    global _WOSAC_BATCH_CPU_OPS_LOADED, _WOSAC_BATCH_CPU_OPS, _WOSAC_HIST_REDUCE_CPU_OP
    if not _WOSAC_BATCH_CPU_OPS_LOADED:
        _WOSAC_BATCH_CPU_OPS_LOADED = True
        try:
            import pufferlib._C  # noqa: F401

            ops = (
                getattr(torch.ops.pufferlib, "wosac_check_identical_rollouts_cpu", None),
                getattr(torch.ops.pufferlib, "wosac_kinematic_features_mt_cpu", None),
                getattr(torch.ops.pufferlib, "wosac_interaction_batch_cpu", None),
                getattr(torch.ops.pufferlib, "wosac_map_batch_cpu", None),
                getattr(torch.ops.pufferlib, "wosac_displacement_error_mt_cpu", None),
                getattr(torch.ops.pufferlib, "wosac_histogram_ll_timeseries_mt_cpu", None),
            )
            if all(op is not None for op in ops):
                _WOSAC_BATCH_CPU_OPS = ops
                _WOSAC_HIST_REDUCE_CPU_OP = getattr(
                    torch.ops.pufferlib, "wosac_histogram_ll_reduce_mt_cpu", None
                )
        except (ImportError, AttributeError):
            _WOSAC_BATCH_CPU_OPS = None
            _WOSAC_HIST_REDUCE_CPU_OP = None
    return _WOSAC_BATCH_CPU_OPS


class WOSACEvaluator:
    """Evaluates policys on the Waymo Open Sim Agent Challenge (WOSAC) in PufferDrive. Info and links in the readme."""

    def __init__(self, config: Dict):
        self.config = config
        self.num_steps = 91  # Hardcoded for WOSAC (9.1s at 10Hz)
        self.init_steps = config.get("eval", {}).get("wosac_init_steps", 0)
        self.sim_steps = self.num_steps - self.init_steps
        self.num_rollouts = config.get("eval", {}).get("wosac_num_rollouts", 32)
        raw_device = config.get("train", {}).get("device", "auto")
        self.device = resolve_device(raw_device, workload="wosac_metrics")
        self._raw_num_workers = config.get("eval", {}).get(
            "num_workers",
            config.get("realism", {}).get("num_workers", 1),
        )
        self.resolved_num_workers = 1

        wosac_metrics_path = os.path.join(os.path.dirname(__file__), "wosac.ini")
        self.metrics_config = configparser.ConfigParser()
        self.metrics_config.read(wosac_metrics_path)

    def _compute_metametric(self, metrics: pd.Series) -> float:
        metametric = 0.0
        for field_name in _METRIC_FIELD_NAMES:
            likelihood_field_name = "likelihood_" + field_name
            weight = self.metrics_config.getfloat(field_name, "metametric_weight")
            metric_score = metrics[likelihood_field_name]
            metametric += weight * metric_score

        return metametric

    def _get_histogram_params(self, metric_name: str):
        return (
            self.metrics_config.getfloat(metric_name, "histogram.min_val"),
            self.metrics_config.getfloat(metric_name, "histogram.max_val"),
            self.metrics_config.getint(metric_name, "histogram.num_bins"),
            self.metrics_config.getfloat(metric_name, "histogram.additive_smoothing_pseudocount"),
            self.metrics_config.getboolean(metric_name, "independent_timesteps"),
        )

    def collect_ground_truth_trajectories(self, puffer_env):
        """Collect ground truth data for evaluation.
        Returns:
            trajectories: dict with keys 'x', 'y', 'z', 'heading', 'id'
                        each of shape (num_agents, 1, num_steps) for trajectory data
        """
        return puffer_env.get_ground_truth_trajectories()

    def collect_simulated_trajectories(self, args, puffer_env, policy):
        """Roll out policy in env and collect trajectories.
        Returns:
            trajectories: dict with keys 'x', 'y', 'z', 'heading' each of shape
                (num_agents, num_rollouts, num_steps)
        """

        driver = puffer_env.driver_env
        num_agents = puffer_env.observation_space.shape[0]
        device = resolve_device(args["train"]["device"], workload="ppo_inference")

        from pufferlib.ocean.drive import binding as _drive_binding
        from pufferlib.ocean.drive.drive import Drive as _DriveCls

        has_c_fast = (
            hasattr(driver, "c_envs")
            and driver.c_envs is not None
            and hasattr(_drive_binding, "vec_record_global_agent_state_step")
        )
        can_stage = (
            has_c_fast
            and hasattr(_drive_binding, "vec_wosac_record_stage_step")
            and hasattr(_drive_binding, "vec_wosac_commit_rollout")
            and num_agents == getattr(driver, "num_agents", num_agents)
        )
        driver_rf = int(getattr(driver, "resample_frequency", 0) or 0)
        can_fused_step = (
            can_stage
            and puffer_env is driver
            and type(driver).step is _DriveCls.step
            and not getattr(driver, "placeholder_agents", False)
            and (driver_rf <= 0 or driver_rf >= self.sim_steps)
            and hasattr(_drive_binding, "vec_wosac_record_and_step")
        )

        trajectories = {
            "x": np.empty((num_agents, self.num_rollouts, self.sim_steps), dtype=np.float32),
            "y": np.empty((num_agents, self.num_rollouts, self.sim_steps), dtype=np.float32),
            "z": np.empty((num_agents, self.num_rollouts, self.sim_steps), dtype=np.float32),
            "heading": np.empty((num_agents, self.num_rollouts, self.sim_steps), dtype=np.float32),
            "id": (
                np.zeros((num_agents, self.num_rollouts, self.sim_steps), dtype=np.int32)
                if not can_stage
                else None
            ),
        }

        saved_report_interval = getattr(driver, "report_interval", 1)
        saved_skip_obs = bool(getattr(driver, "skip_observations", False))
        saved_skip_metrics = int(getattr(driver, "skip_metrics", 0))
        enabled_skip_metrics = False
        toggled_skip_obs = False
        if has_c_fast:
            if (
                getattr(driver, "collision_behavior", 1) in (0, 1, 2)
                and getattr(driver, "offroad_behavior", 1) in (0, 1, 2)
                and getattr(driver, "goal_behavior", 0) in (2, 3, 4)
                and not getattr(driver, "reward_conditioning", 0)
                and hasattr(_drive_binding, "vec_set_skip_metrics")
            ):
                _drive_binding.vec_set_skip_metrics(driver.c_envs, 2)
                enabled_skip_metrics = True
            if not getattr(policy, "requires_observations", True) and not saved_skip_obs:
                _drive_binding.vec_set_skip_observations(driver.c_envs, 1)
                toggled_skip_obs = True
            if hasattr(driver, "report_interval"):
                driver.report_interval = 0

        id_1d = np.empty(num_agents, dtype=np.int32) if has_c_fast else None
        if can_stage:
            stage_x = np.empty((self.sim_steps, num_agents), dtype=np.float32)
            stage_y = np.empty((self.sim_steps, num_agents), dtype=np.float32)
            stage_z = np.empty((self.sim_steps, num_agents), dtype=np.float32)
            stage_h = np.empty((self.sim_steps, num_agents), dtype=np.float32)
            commit_nw = int(getattr(driver, "num_workers", 1))
            is_cont = bool(getattr(driver, "_action_type_flag", 1) == 1)

        try:
            for rollout_idx in range(self.num_rollouts):
                print(f"\rCollecting rollout {rollout_idx + 1}/{self.num_rollouts}...", end="", flush=True)
                obs, info = puffer_env.reset()
                state = {}
                if args["train"]["use_rnn"]:
                    state = dict(
                        lstm_h=torch.zeros(num_agents, policy.hidden_size, device=device),
                        lstm_c=torch.zeros(num_agents, policy.hidden_size, device=device),
                    )

                for time_idx in range(self.sim_steps):
                    cur_id_buf = id_1d if (rollout_idx == 0 and time_idx == 0) else None
                    if not can_fused_step:
                        if can_stage:
                            _drive_binding.vec_wosac_record_stage_step(
                                driver.c_envs,
                                int(time_idx),
                                stage_x,
                                stage_y,
                                stage_z,
                                stage_h,
                                cur_id_buf,
                            )
                            if cur_id_buf is not None:
                                out_id = np.empty((num_agents, self.num_rollouts, self.sim_steps), dtype=np.int32)
                                if hasattr(_drive_binding, "vec_wosac_fill_id"):
                                    _drive_binding.vec_wosac_fill_id(id_1d, out_id, commit_nw)
                                else:
                                    out_id[:] = id_1d[:, np.newaxis, np.newaxis]
                                trajectories["id"] = out_id
                        elif has_c_fast:
                            _drive_binding.vec_record_global_agent_state_step(
                                driver.c_envs,
                                int(rollout_idx),
                                int(time_idx),
                                trajectories["x"],
                                trajectories["y"],
                                trajectories["z"],
                                trajectories["heading"],
                                cur_id_buf,
                            )
                            if cur_id_buf is not None:
                                trajectories["id"][:] = cur_id_buf[:, None, None]
                        else:
                            agent_state = driver.get_global_agent_state()
                            trajectories["x"][:, rollout_idx, time_idx] = agent_state["x"]
                            trajectories["y"][:, rollout_idx, time_idx] = agent_state["y"]
                            trajectories["z"][:, rollout_idx, time_idx] = agent_state["z"]
                            trajectories["heading"][:, rollout_idx, time_idx] = agent_state["heading"]
                            trajectories["id"][:, rollout_idx, time_idx] = agent_state["id"]

                    # Step policy
                    with torch.inference_mode():
                        ob_tensor = torch.as_tensor(obs).to(device)
                        logits, value = policy.forward_eval(ob_tensor, state)
                        action, logprob, _ = pufferlib.pytorch.sample_logits(logits)
                        action_np = action.cpu().numpy().reshape(puffer_env.action_space.shape)

                    if isinstance(logits, torch.distributions.Normal):
                        action_np = np.clip(action_np, puffer_env.action_space.low, puffer_env.action_space.high)

                    if can_fused_step:
                        act_arr = None
                        if isinstance(action_np, np.ndarray) and action_np.flags.c_contiguous:
                            if (
                                is_cont
                                and action_np.dtype == np.float32
                                and action_np.ndim == 2
                                and action_np.shape[0] == num_agents
                                and action_np.shape[1] == 2
                            ):
                                act_arr = action_np
                            elif (
                                not is_cont
                                and action_np.dtype in (np.int32, np.int64)
                                and action_np.ndim == 1
                                and action_np.shape[0] == num_agents
                            ):
                                act_arr = action_np
                        if act_arr is None:
                            driver.actions[:] = action_np
                        _drive_binding.vec_wosac_record_and_step(
                            driver.c_envs,
                            act_arr,
                            int(time_idx),
                            stage_x,
                            stage_y,
                            stage_z,
                            stage_h,
                            cur_id_buf,
                        )
                        driver.tick += 1
                        if driver_rf > 0 and driver.tick % driver_rf == 0:
                            driver.truncations[:] = 1.0
                        obs = driver.observations
                        if cur_id_buf is not None:
                            out_id = np.empty((num_agents, self.num_rollouts, self.sim_steps), dtype=np.int32)
                            if hasattr(_drive_binding, "vec_wosac_fill_id"):
                                _drive_binding.vec_wosac_fill_id(id_1d, out_id, commit_nw)
                            else:
                                out_id[:] = id_1d[:, np.newaxis, np.newaxis]
                            trajectories["id"] = out_id
                    else:
                        obs, _, _, _, _ = puffer_env.step(action_np)

                if can_stage:
                    _drive_binding.vec_wosac_commit_rollout(
                        stage_x,
                        stage_y,
                        stage_z,
                        stage_h,
                        int(rollout_idx),
                        trajectories["x"],
                        trajectories["y"],
                        trajectories["z"],
                        trajectories["heading"],
                        None,
                        commit_nw,
                    )
            if trajectories["id"] is None:
                trajectories["id"] = np.zeros((num_agents, self.num_rollouts, self.sim_steps), dtype=np.int32)
        finally:
            if has_c_fast:
                if hasattr(driver, "report_interval"):
                    driver.report_interval = saved_report_interval
                if enabled_skip_metrics:
                    _drive_binding.vec_set_skip_metrics(driver.c_envs, saved_skip_metrics)
                if toggled_skip_obs:
                    _drive_binding.vec_set_skip_observations(driver.c_envs, 0)

        return trajectories

    def _resolve_metric_workers(self, num_unique_scenarios: int, num_rollouts: int, num_workers=None) -> int:
        req = self._raw_num_workers if num_workers is None else num_workers
        in_process = str(self.device).strip().lower() == "cpu" and _get_wosac_batch_cpu_ops() is not None
        return resolve_wosac_metric_workers(
            req,
            metrics_device=self.device,
            num_maps=num_unique_scenarios,
            num_rollouts=num_rollouts,
            in_process=in_process,
        )

    def compute_metrics(
        self,
        ground_truth_trajectories: Dict,
        simulated_trajectories: Dict,
        agent_state: Dict,
        road_edge_polylines: Dict,
        aggregate_results: bool = False,
        num_workers=None,
    ) -> Dict:
        """Compute realism metrics comparing simulated and ground truth trajectories.

        Args:
            ground_truth_trajectories: Dict with keys ['x', 'y', 'z', 'heading', 'id', 'scenario_id', 'valid']
            simulated_trajectories: Dict with keys ['x', 'y', 'z', 'heading', 'id']
            agent_state: Dict with length and width of agents.
            road_edge_polylines: Dict with keys ['x', 'y', 'lengths', 'scenario_id']
            aggregate_results: If True return aggregate dict, else per-scenario DataFrame.
            num_workers: Optional override for CPU scenario-group sharding workers
                (``"auto"`` or positive int). Manual overrides always win.

        Note: z-position currently not used.

        Returns:
            Dictionary with scores per scenario_id (or aggregate dict)
        """
        eval_mask = np.asarray(ground_truth_trajectories["id"])[:, 0] >= 0
        sids_flat = np.asarray(ground_truth_trajectories["scenario_id"]).reshape(-1)
        num_unique = int(np.unique(sids_flat[eval_mask]).size)
        num_eval = int(np.count_nonzero(eval_mask))
        num_agents = int(eval_mask.shape[0])
        num_rollouts = int(simulated_trajectories["x"].shape[1])
        effective_workers = self._resolve_metric_workers(num_unique, num_rollouts, num_workers=num_workers)
        resolved_workers = max(1, min(effective_workers, num_unique)) if num_unique > 0 else 1
        self.resolved_num_workers = resolved_workers

        dev_str = str(self.device)
        batch_ops = _get_wosac_batch_cpu_ops() if dev_str == "cpu" else None
        cuda_ops = _get_wosac_batch_cuda_ops() if dev_str.startswith("cuda") else None
        if batch_ops is not None and num_unique > 0:
            req_w = self._raw_num_workers if num_workers is None else num_workers
            if not is_auto(req_w):
                explicit_w = resolve_num_workers(req_w, workload="wosac_metrics", device="cpu", in_process=True)
                internal_workers = max(1, min(explicit_w, max(num_unique * num_rollouts, num_eval)))
            elif num_agents >= 128 or num_eval * num_rollouts >= 256:
                internal_workers = resolve_num_workers(
                    "auto",
                    workload="wosac_metrics",
                    device="cpu",
                    num_items=max(num_unique * num_rollouts, num_eval),
                    in_process=True,
                )
            else:
                internal_workers = resolved_workers
            scene_level_results = self._compute_metrics_scene_df_fast_cpu(
                ground_truth_trajectories,
                simulated_trajectories,
                agent_state,
                road_edge_polylines,
                num_workers=internal_workers,
                batch_ops=batch_ops,
            )
        elif cuda_ops is not None and num_unique > 0:
            scene_level_results = self._compute_metrics_scene_df_fast_cuda(
                ground_truth_trajectories,
                simulated_trajectories,
                agent_state,
                road_edge_polylines,
                cuda_ops=cuda_ops,
            )
        elif effective_workers <= 1:
            scene_level_results = self._compute_metrics_scene_df(
                ground_truth_trajectories,
                simulated_trajectories,
                agent_state,
                road_edge_polylines,
            )
        else:
            shards = shard_wosac_inputs_by_scenario(
                ground_truth_trajectories,
                simulated_trajectories,
                agent_state,
                road_edge_polylines,
                num_shards=effective_workers,
            )
            if len(shards) <= 1:
                self.resolved_num_workers = 1
                scene_level_results = self._compute_metrics_scene_df(
                    ground_truth_trajectories,
                    simulated_trajectories,
                    agent_state,
                    road_edge_polylines,
                )
            else:
                self.resolved_num_workers = len(shards)
                worker_cfg = {
                    "eval": {
                        "wosac_init_steps": self.init_steps,
                        "wosac_num_rollouts": self.num_rollouts,
                        "num_workers": 1,
                    },
                    "train": {"device": "cpu"},
                }
                payloads = [(worker_cfg, s_gt, s_sim, s_st, s_re) for (s_gt, s_sim, s_st, s_re) in shards]
                saved_env = {k: os.environ.get(k) for k in _WOSAC_WORKER_THREAD_ENV_KEYS}
                ctx = mp.get_context("spawn")
                try:
                    for k in _WOSAC_WORKER_THREAD_ENV_KEYS:
                        os.environ[k] = "1"
                    pool = ctx.Pool(processes=len(shards), initializer=_wosac_metrics_worker_init)
                finally:
                    for k, old_val in saved_env.items():
                        if old_val is None:
                            os.environ.pop(k, None)
                        else:
                            os.environ[k] = old_val

                try:
                    shard_dfs = pool.map(_wosac_metrics_worker_run, payloads)
                    pool.close()
                    pool.join()
                except BaseException:
                    pool.terminate()
                    pool.join()
                    raise

                non_empty = [df for df in shard_dfs if df is not None and len(df) > 0]
                if non_empty:
                    scene_level_results = pd.concat(non_empty, axis=0).sort_index()
                else:
                    scene_level_results = pd.DataFrame(
                        columns=["num_agents", *_SCENE_METRIC_COL_ORDER, "realism_meta_score"],
                        index=pd.Index([], name="scenario_id"),
                    )

        # Canonicalize column memory layout so DataFrame.mean() is bit-exact across worker counts
        if len(scene_level_results) > 0:
            scene_level_results = pd.DataFrame(
                {col: np.ascontiguousarray(scene_level_results[col].to_numpy()) for col in scene_level_results.columns},
                index=scene_level_results.index,
            )

        if aggregate_results:
            aggregate_metrics = scene_level_results.mean().to_dict()
            aggregate_metrics["total_num_agents"] = scene_level_results["num_agents"].sum()
            # Convert numpy types to Python native types
            return {k: v.item() if hasattr(v, "item") else v for k, v in aggregate_metrics.items()}
        else:
            print("\n Scene-level results:\n")
            print(scene_level_results)

            print(f"\n Overall realism meta score: {scene_level_results['realism_meta_score'].mean():.4f}")
            print(f"\n Overall minADE: {scene_level_results['min_ade'].mean():.4f}")
            print(f"\n Overall ADE: {scene_level_results['ade'].mean():.4f}")

            return scene_level_results

    def _compute_metrics_scene_df(
        self,
        ground_truth_trajectories: Dict,
        simulated_trajectories: Dict,
        agent_state: Dict,
        road_edge_polylines: Dict,
    ) -> pd.DataFrame:
        """Compute per-scenario WOSAC DataFrame on a single shard/process."""
        # Ensure the id order matches exactly for simulated and ground truth
        assert np.array_equal(simulated_trajectories["id"][:, 0:1, 0], ground_truth_trajectories["id"]), (
            "Agent IDs don't match between simulated and ground truth trajectories"
        )

        eval_mask = ground_truth_trajectories["id"][:, 0] >= 0

        # Extract trajectories
        sim_x = simulated_trajectories["x"]
        sim_y = simulated_trajectories["y"]
        sim_heading = simulated_trajectories["heading"]
        ref_x = ground_truth_trajectories["x"]
        ref_y = ground_truth_trajectories["y"]
        ref_heading = ground_truth_trajectories["heading"]
        ref_valid = ground_truth_trajectories["valid"]
        agent_length = agent_state["length"]
        agent_width = agent_state["width"]
        scenario_ids = ground_truth_trajectories["scenario_id"]

        # is_vehicle flag for TTC filtering (only vehicles, not pedestrians/cyclists)
        is_vehicle = ground_truth_trajectories.get("is_vehicle")

        # We evaluate the metrics only for the Tracks to Predict.
        eval_sim_x = sim_x[eval_mask]
        eval_sim_y = sim_y[eval_mask]
        eval_sim_heading = sim_heading[eval_mask]
        eval_ref_x = ref_x[eval_mask]
        eval_ref_y = ref_y[eval_mask]
        eval_ref_heading = ref_heading[eval_mask]
        eval_ref_valid = ref_valid[eval_mask]
        eval_agent_length = agent_length[eval_mask]
        eval_agent_width = agent_width[eval_mask]
        eval_scenario_ids = scenario_ids[eval_mask]

        if is_vehicle is not None:
            eval_is_vehicle = is_vehicle[eval_mask]
        else:
            eval_is_vehicle = None

        # Detect identical deterministic rollouts once: compute R=1 features & broadcast (exact, R-fold speedup)
        num_rollouts = sim_x.shape[1]
        identical_rollouts = (
            num_rollouts > 1
            and (sim_x.shape[2] == 0 or bool(np.all(sim_x[:, 1, 0] == sim_x[:, 0, 0])))
            and bool(np.all(sim_x[:, 1:, :] == sim_x[:, :1, :]))
            and bool(np.all(sim_y[:, 1:, :] == sim_y[:, :1, :]))
            and bool(np.all(sim_heading[:, 1:, :] == sim_heading[:, :1, :]))
        )

        # Compute features
        # Kinematics-related features
        if identical_rollouts:
            s_ls, s_la, s_as, s_aa = metrics.compute_kinematic_features(
                eval_sim_x[:, :1, :], eval_sim_y[:, :1, :], eval_sim_heading[:, :1, :]
            )
            sim_linear_speed = np.broadcast_to(s_ls, eval_sim_x.shape)
            sim_linear_accel = np.broadcast_to(s_la, eval_sim_x.shape)
            sim_angular_speed = np.broadcast_to(s_as, eval_sim_x.shape)
            sim_angular_accel = np.broadcast_to(s_aa, eval_sim_x.shape)
        else:
            sim_linear_speed, sim_linear_accel, sim_angular_speed, sim_angular_accel = metrics.compute_kinematic_features(
                eval_sim_x, eval_sim_y, eval_sim_heading
            )

        ref_linear_speed, ref_linear_accel, ref_angular_speed, ref_angular_accel = metrics.compute_kinematic_features(
            eval_ref_x, eval_ref_y, eval_ref_heading
        )

        # Get the log speed (linear and angular) validity. Since this is computed by
        # a delta between steps i-1 and i+1, we verify that both of these are
        # valid (logical and).
        speed_validity, acceleration_validity = metrics.compute_kinematic_validity(ref_valid[eval_mask])

        # Interaction-related features
        if identical_rollouts:
            s_sd1, s_col1, s_ttc1 = metrics.compute_interaction_features(
                sim_x[:, :1, :],
                sim_y[:, :1, :],
                sim_heading[:, :1, :],
                scenario_ids,
                agent_length,
                agent_width,
                eval_mask,
                device=self.device,
            )
            sim_signed_distances = np.broadcast_to(s_sd1, (s_sd1.shape[0], num_rollouts, s_sd1.shape[2]))
            sim_collision_per_step = np.broadcast_to(s_col1, (s_col1.shape[0], num_rollouts, s_col1.shape[2]))
            sim_time_to_collision = np.broadcast_to(s_ttc1, (s_ttc1.shape[0], num_rollouts, s_ttc1.shape[2]))
        else:
            sim_signed_distances, sim_collision_per_step, sim_time_to_collision = metrics.compute_interaction_features(
                sim_x, sim_y, sim_heading, scenario_ids, agent_length, agent_width, eval_mask, device=self.device
            )

        ref_signed_distances, ref_collision_per_step, ref_time_to_collision = metrics.compute_interaction_features(
            ref_x,
            ref_y,
            ref_heading,
            scenario_ids,
            agent_length,
            agent_width,
            eval_mask,
            device=self.device,
            valid=ref_valid,
        )

        # Map-based features (share prepared road-edge segments across sim and ref)
        precomputed_segs: dict = {}
        if identical_rollouts:
            s_re1, s_off1 = metrics.compute_map_features(
                eval_sim_x[:, :1, :],
                eval_sim_y[:, :1, :],
                eval_sim_heading[:, :1, :],
                eval_scenario_ids,
                eval_agent_length,
                eval_agent_width,
                road_edge_polylines,
                device=self.device,
                precomputed_segs=precomputed_segs,
            )
            sim_distance_to_road_edge = np.broadcast_to(s_re1, (s_re1.shape[0], num_rollouts, s_re1.shape[2]))
            sim_offroad_per_step = np.broadcast_to(s_off1, (s_off1.shape[0], num_rollouts, s_off1.shape[2]))
        else:
            sim_distance_to_road_edge, sim_offroad_per_step = metrics.compute_map_features(
                eval_sim_x,
                eval_sim_y,
                eval_sim_heading,
                eval_scenario_ids,
                eval_agent_length,
                eval_agent_width,
                road_edge_polylines,
                device=self.device,
                precomputed_segs=precomputed_segs,
            )

        ref_distance_to_road_edge, ref_offroad_per_step = metrics.compute_map_features(
            eval_ref_x,
            eval_ref_y,
            eval_ref_heading,
            eval_scenario_ids,
            eval_agent_length,
            eval_agent_width,
            road_edge_polylines,
            device=self.device,
            valid=eval_ref_valid,
            precomputed_segs=precomputed_segs,
        )

        # Compute realism metrics
        # Average Displacement Error (ADE) and minADE
        # Note: This metric is not included in the scoring meta-metric, as per WOSAC rules.
        if identical_rollouts:
            ade, min_ade = metrics.compute_displacement_error(
                eval_sim_x[:, :1, :], eval_sim_y[:, :1, :], eval_ref_x, eval_ref_y, eval_ref_valid
            )
        else:
            ade, min_ade = metrics.compute_displacement_error(
                eval_sim_x, eval_sim_y, eval_ref_x, eval_ref_y, eval_ref_valid
            )

        # Log-likelihood metrics
        # Kinematic features log-likelihoods
        min_val, max_val, num_bins, additive_smoothing, independent_timesteps = self._get_histogram_params(
            "linear_speed"
        )
        linear_speed_log_likelihood = estimators.log_likelihood_estimate_timeseries(
            log_values=ref_linear_speed,
            sim_values=sim_linear_speed,
            treat_timesteps_independently=independent_timesteps,
            min_val=min_val,
            max_val=max_val,
            num_bins=num_bins,
            additive_smoothing=additive_smoothing,
            sanity_check=False,
        )

        min_val, max_val, num_bins, additive_smoothing, independent_timesteps = self._get_histogram_params(
            "linear_acceleration"
        )
        linear_accel_log_likelihood = estimators.log_likelihood_estimate_timeseries(
            log_values=ref_linear_accel,
            sim_values=sim_linear_accel,
            treat_timesteps_independently=independent_timesteps,
            min_val=min_val,
            max_val=max_val,
            num_bins=num_bins,
            additive_smoothing=additive_smoothing,
            sanity_check=False,
        )

        min_val, max_val, num_bins, additive_smoothing, independent_timesteps = self._get_histogram_params(
            "angular_speed"
        )
        angular_speed_log_likelihood = estimators.log_likelihood_estimate_timeseries(
            log_values=ref_angular_speed,
            sim_values=sim_angular_speed,
            treat_timesteps_independently=independent_timesteps,
            min_val=min_val,
            max_val=max_val,
            num_bins=num_bins,
            additive_smoothing=additive_smoothing,
            sanity_check=False,
        )

        min_val, max_val, num_bins, additive_smoothing, independent_timesteps = self._get_histogram_params(
            "angular_acceleration"
        )
        angular_accel_log_likelihood = estimators.log_likelihood_estimate_timeseries(
            log_values=ref_angular_accel,
            sim_values=sim_angular_accel,
            treat_timesteps_independently=independent_timesteps,
            min_val=min_val,
            max_val=max_val,
            num_bins=num_bins,
            additive_smoothing=additive_smoothing,
            sanity_check=False,
        )

        min_val, max_val, num_bins, additive_smoothing, independent_timesteps = self._get_histogram_params(
            "distance_to_nearest_object"
        )
        distance_to_nearest_object_log_likelihood = estimators.log_likelihood_estimate_timeseries(
            log_values=ref_signed_distances,
            sim_values=sim_signed_distances,
            treat_timesteps_independently=independent_timesteps,
            min_val=min_val,
            max_val=max_val,
            num_bins=num_bins,
            additive_smoothing=additive_smoothing,
            sanity_check=False,
        )

        min_val, max_val, num_bins, additive_smoothing, independent_timesteps = self._get_histogram_params(
            "time_to_collision"
        )
        time_to_collision_log_likelihood = estimators.log_likelihood_estimate_timeseries(
            log_values=ref_time_to_collision,
            sim_values=sim_time_to_collision,
            treat_timesteps_independently=independent_timesteps,
            min_val=min_val,
            max_val=max_val,
            num_bins=num_bins,
            additive_smoothing=additive_smoothing,
            sanity_check=False,
        )

        # Map-based features log-likelihoods
        min_val, max_val, num_bins, additive_smoothing, independent_timesteps = self._get_histogram_params(
            "distance_to_road_edge"
        )
        distance_to_road_edge_log_likelihood = estimators.log_likelihood_estimate_timeseries(
            log_values=ref_distance_to_road_edge,
            sim_values=sim_distance_to_road_edge,
            treat_timesteps_independently=independent_timesteps,
            min_val=min_val,
            max_val=max_val,
            num_bins=num_bins,
            additive_smoothing=additive_smoothing,
            sanity_check=False,
        )

        speed_log_ll = metrics._reduce_average_with_validity(
            linear_speed_log_likelihood,
            speed_validity[:, 0, :],
            axis=1,
        )

        accel_log_ll = metrics._reduce_average_with_validity(
            linear_accel_log_likelihood,
            acceleration_validity[:, 0, :],
            axis=1,
        )

        angular_speed_log_ll = metrics._reduce_average_with_validity(
            angular_speed_log_likelihood,
            speed_validity[:, 0, :],
            axis=1,
        )

        angular_accel_log_ll = metrics._reduce_average_with_validity(
            angular_accel_log_likelihood,
            acceleration_validity[:, 0, :],
            axis=1,
        )

        distance_to_nearest_object_log_ll = metrics._reduce_average_with_validity(
            distance_to_nearest_object_log_likelihood,
            eval_ref_valid[:, 0, :],
            axis=1,
        )

        # TTC is computed only for vehicles (not pedestrians/cyclists)
        if eval_is_vehicle is not None:
            ttc_valid = eval_ref_valid & np.asarray(eval_is_vehicle).reshape(-1, 1, 1).astype(bool)
        else:
            ttc_valid = eval_ref_valid
        time_to_collision_log_ll = metrics._reduce_average_with_validity(
            time_to_collision_log_likelihood,
            ttc_valid[:, 0, :],
            axis=1,
        )

        distance_to_road_edge_log_ll = metrics._reduce_average_with_validity(
            distance_to_road_edge_log_likelihood,
            eval_ref_valid[:, 0, :],
            axis=1,
        )

        # Collision likelihood is computed by aggregating in time. For invalid objects
        # in the logged scenario, we need to filter possible collisions in simulation.
        # `sim_collision_indication` shape: (n_samples, n_objects).

        sim_collision_indication = np.any(np.where(eval_ref_valid, sim_collision_per_step, False), axis=2)
        ref_collision_indication = np.any(np.where(eval_ref_valid, ref_collision_per_step, False), axis=2)

        sim_num_collisions = np.mean(sim_collision_indication, axis=1)
        ref_num_collisions = np.mean(ref_collision_indication, axis=1)

        collision_log_ll = estimators.log_likelihood_estimate_scenario_level(
            log_values=ref_collision_indication[:, 0],
            sim_values=sim_collision_indication,
            min_val=0.0,
            max_val=1.0,
            num_bins=2,
            use_bernoulli=True,
        )

        # Offroad likelihood (same pattern as collision)
        sim_offroad_indication = np.any(np.where(eval_ref_valid, sim_offroad_per_step, False), axis=2)
        ref_offroad_indication = np.any(np.where(eval_ref_valid, ref_offroad_per_step, False), axis=2)

        sim_num_offroad = np.mean(sim_offroad_indication, axis=1)
        ref_num_offroad = np.mean(ref_offroad_indication, axis=1)

        offroad_log_ll = estimators.log_likelihood_estimate_scenario_level(
            log_values=ref_offroad_indication[:, 0],
            sim_values=sim_offroad_indication,
            min_val=0.0,
            max_val=1.0,
            num_bins=2,
            use_bernoulli=True,
        )

        # Get agent IDs
        eval_agent_ids = ground_truth_trajectories["id"][eval_mask]

        # Store log-likelihoods in DataFrame (exp applied after scene-level averaging)
        df = pd.DataFrame(
            {
                "agent_id": eval_agent_ids.flatten(),
                "scenario_id": eval_scenario_ids.flatten(),
                "num_collisions_sim": sim_num_collisions.flatten(),
                "num_collisions_ref": ref_num_collisions.flatten(),
                "num_offroad_sim": sim_num_offroad.flatten(),
                "num_offroad_ref": ref_num_offroad.flatten(),
                "ade": ade,
                "min_ade": min_ade,
                "likelihood_linear_speed": speed_log_ll,
                "likelihood_linear_acceleration": accel_log_ll,
                "likelihood_angular_speed": angular_speed_log_ll,
                "likelihood_angular_acceleration": angular_accel_log_ll,
                "likelihood_distance_to_nearest_object": distance_to_nearest_object_log_ll,
                "likelihood_time_to_collision": time_to_collision_log_ll,
                "likelihood_collision_indication": collision_log_ll,
                "likelihood_distance_to_road_edge": distance_to_road_edge_log_ll,
                "likelihood_offroad_indication": offroad_log_ll,
            }
        )

        scene_level_results = df.groupby("scenario_id")[
            [
                "ade",
                "min_ade",
                "num_collisions_sim",
                "num_collisions_ref",
                "num_offroad_sim",
                "num_offroad_ref",
                "likelihood_linear_speed",
                "likelihood_linear_acceleration",
                "likelihood_angular_speed",
                "likelihood_angular_acceleration",
                "likelihood_distance_to_nearest_object",
                "likelihood_time_to_collision",
                "likelihood_collision_indication",
                "likelihood_distance_to_road_edge",
                "likelihood_offroad_indication",
            ]
        ].mean()

        # Convert log-likelihoods to probabilities AFTER scene-level averaging
        likelihood_cols = [c for c in scene_level_results.columns if c.startswith("likelihood_")]
        scene_level_results[likelihood_cols] = np.exp(scene_level_results[likelihood_cols])

        meta_score = np.zeros(len(scene_level_results), dtype=np.float64)
        for field_name in _METRIC_FIELD_NAMES:
            weight = self.metrics_config.getfloat(field_name, "metametric_weight")
            meta_score += weight * scene_level_results["likelihood_" + field_name].to_numpy(dtype=np.float64)
        scene_level_results["realism_meta_score"] = meta_score
        scene_level_results["num_agents"] = df.groupby("scenario_id").size()
        scene_level_results = scene_level_results[
            ["num_agents"] + [col for col in scene_level_results.columns if col != "num_agents"]
        ]
        return scene_level_results

    def _compute_metrics_scene_df_fast_cpu(
        self,
        ground_truth_trajectories: Dict,
        simulated_trajectories: Dict,
        agent_state: Dict,
        road_edge_polylines: Dict,
        num_workers: int,
        batch_ops,
    ) -> pd.DataFrame:
        """In-process multi-threaded C++ WOSAC metrics engine (zero spawn, zero pickle IPC, zero deep copies)."""
        (
            check_identical_op,
            kinematic_mt_op,
            interaction_batch_op,
            map_batch_op,
            disp_mt_op,
            hist_mt_op,
        ) = batch_ops

        assert np.array_equal(simulated_trajectories["id"][:, 0:1, 0], ground_truth_trajectories["id"]), (
            "Agent IDs don't match between simulated and ground truth trajectories"
        )

        eval_mask = np.asarray(ground_truth_trajectories["id"])[:, 0] >= 0
        eval_indices = np.flatnonzero(eval_mask).astype(np.int64, copy=False)
        E = int(eval_indices.size)
        if E == 0:
            return self._compute_metrics_scene_df(
                ground_truth_trajectories, simulated_trajectories, agent_state, road_edge_polylines
            )

        raw_sim_x = np.asarray(simulated_trajectories["x"])
        num_agents = int(raw_sim_x.shape[0])
        num_rollouts = int(raw_sim_x.shape[1])
        nw = max(1, int(num_workers))

        sim_x, x_bcast = _unwrap_rollout_array(raw_sim_x)
        sim_y, y_bcast = _unwrap_rollout_array(simulated_trajectories["y"])
        sim_heading, h_bcast = _unwrap_rollout_array(simulated_trajectories["heading"])
        ref_x = np.ascontiguousarray(ground_truth_trajectories["x"])
        ref_y = np.ascontiguousarray(ground_truth_trajectories["y"])
        ref_heading = np.ascontiguousarray(ground_truth_trajectories["heading"])
        ref_valid_bool = np.ascontiguousarray(ground_truth_trajectories["valid"], dtype=bool)
        agent_length = np.ascontiguousarray(agent_state["length"], dtype=np.float32)
        agent_width = np.ascontiguousarray(agent_state["width"], dtype=np.float32)
        scenario_ids = np.asarray(ground_truth_trajectories["scenario_id"])
        sids_flat = scenario_ids.reshape(-1)
        is_vehicle = ground_truth_trajectories.get("is_vehicle")

        sim_x_t = torch.from_numpy(sim_x)
        sim_y_t = torch.from_numpy(sim_y)
        sim_h_t = torch.from_numpy(sim_heading)
        ref_x_t = torch.from_numpy(ref_x)
        ref_y_t = torch.from_numpy(ref_y)
        ref_h_t = torch.from_numpy(ref_heading)
        ref_v_t = torch.from_numpy(ref_valid_bool)
        len_t = torch.from_numpy(agent_length)
        wid_t = torch.from_numpy(agent_width)
        ev_idx_t = torch.from_numpy(eval_indices)

        if num_rollouts <= 1:
            identical_rollouts = False
        elif x_bcast and y_bcast and h_bcast and not (
            np.isnan(sim_x[:, 0]).any()
            or np.isnan(sim_y[:, 0]).any()
            or np.isnan(sim_heading[:, 0]).any()
        ):
            identical_rollouts = True
        else:
            x_eq = (x_bcast and not np.isnan(sim_x[:, 0]).any()) or (
                not x_bcast and bool(check_identical_op(sim_x_t, sim_x_t, sim_x_t, nw))
            )
            y_eq = (y_bcast and not np.isnan(sim_y[:, 0]).any()) or (
                not y_bcast and x_eq and bool(check_identical_op(sim_y_t, sim_y_t, sim_y_t, nw))
            )
            h_eq = (h_bcast and not np.isnan(sim_heading[:, 0]).any()) or (
                not h_bcast and bool(check_identical_op(sim_h_t, sim_h_t, sim_h_t, nw))
            )
            identical_rollouts = bool(x_eq and y_eq and h_eq)
            if not identical_rollouts:
                if h_eq and sim_h_t.size(1) > 1:
                    sim_h_t = sim_h_t[:, :1, :].contiguous()
                if x_bcast:
                    sim_x_t = sim_x_t.expand(num_agents, num_rollouts, sim_x_t.size(2)).contiguous()
                if y_bcast:
                    sim_y_t = sim_y_t.expand(num_agents, num_rollouts, sim_y_t.size(2)).contiguous()
        r_sim_use = 1 if identical_rollouts else num_rollouts

        # 1. Kinematics (zero sim_x[eval_mask] copy; runs directly on eval_indices)
        sim_ls_t, sim_la_t, sim_as_t, sim_aa_t = kinematic_mt_op(
            sim_x_t, sim_y_t, sim_h_t, ev_idx_t, r_sim_use, 0.1, nw
        )
        ref_ls_t, ref_la_t, ref_as_t, ref_aa_t = kinematic_mt_op(
            ref_x_t, ref_y_t, ref_h_t, ev_idx_t, 1, 0.1, nw
        )

        eval_ref_valid = ref_valid_bool[eval_indices]
        speed_validity, acceleration_validity = metrics.compute_kinematic_validity(eval_ref_valid)

        # 2. Scenario grouping for interaction & map batch ops (stable order matches single-scenario path)
        sids_i64 = np.asarray(sids_flat, dtype=np.int64)
        ag_order = np.argsort(sids_i64, kind="stable").astype(np.int64, copy=False)
        ag_sorted = sids_i64[ag_order]
        ag_splits = np.flatnonzero(ag_sorted[1:] != ag_sorted[:-1]) + 1
        scen_ag_starts = np.concatenate(([0], ag_splits)).astype(np.int64, copy=False)
        scen_ag_ends = np.concatenate((ag_splits, [num_agents])).astype(np.int64, copy=False)
        eval_to_result = np.full(num_agents, -1, dtype=np.int64)
        eval_to_result[eval_indices] = np.arange(E, dtype=np.int64)

        ag_order_t = torch.from_numpy(ag_order)
        sag_s_t = torch.from_numpy(scen_ag_starts)
        sag_e_t = torch.from_numpy(scen_ag_ends)
        ev2res_t = torch.from_numpy(eval_to_result)
        empty_valid_t = torch.empty((0,), dtype=torch.bool)

        # 3. Fused Interaction features (nearest_obj + collision_indication + TTC, sim & ref)
        sim_sd_t, sim_coll_ind_t, sim_ttc_t = interaction_batch_op(
            sim_x_t, sim_y_t, sim_h_t, empty_valid_t, len_t, wid_t,
            ag_order_t, sag_s_t, sag_e_t, ev2res_t, ref_v_t,
            E, r_sim_use, 0.7, 0.1, nw,
        )
        ref_sd_t, ref_coll_ind_t, ref_ttc_t = interaction_batch_op(
            ref_x_t, ref_y_t, ref_h_t, ref_v_t, len_t, wid_t,
            ag_order_t, sag_s_t, sag_e_t, ev2res_t, ref_v_t,
            E, 1, 0.7, 0.1, nw,
        )

        # 4. Fused Map features (local per-scenario SegBvh built once for both sim & ref, 0% thrashing)
        eval_sids_i64 = sids_i64[eval_indices]
        ev_order = np.argsort(eval_sids_i64, kind="stable").astype(np.int64, copy=False)
        ev_sorted = eval_sids_i64[ev_order]
        ev_splits = np.flatnonzero(ev_sorted[1:] != ev_sorted[:-1]) + 1
        scen_ev_starts = np.concatenate(([0], ev_splits)).astype(np.int64, copy=False)
        scen_ev_ends = np.concatenate((ev_splits, [E])).astype(np.int64, copy=False)
        eval_unique_sids = ev_sorted[scen_ev_starts]

        re_lengths = np.ascontiguousarray(road_edge_polylines["lengths"], dtype=np.int64)
        re_sids_i64 = np.asarray(road_edge_polylines["scenario_id"], dtype=np.int64).reshape(-1)
        re_x = np.ascontiguousarray(road_edge_polylines["x"], dtype=np.float32)
        re_y = np.ascontiguousarray(road_edge_polylines["y"], dtype=np.float32)
        if re_lengths.size > 0:
            poly_pt_offsets = np.empty(re_lengths.size, dtype=np.int64)
            poly_pt_offsets[0] = 0
            if re_lengths.size > 1:
                np.cumsum(re_lengths[:-1], out=poly_pt_offsets[1:])
            pl_order = np.argsort(re_sids_i64, kind="stable").astype(np.int64, copy=False)
            pl_sorted = re_sids_i64[pl_order]
            scen_pl_starts = np.searchsorted(pl_sorted, eval_unique_sids, side="left").astype(np.int64, copy=False)
            scen_pl_ends = np.searchsorted(pl_sorted, eval_unique_sids, side="right").astype(np.int64, copy=False)
        else:
            poly_pt_offsets = np.empty(0, dtype=np.int64)
            pl_order = np.empty(0, dtype=np.int64)
            scen_pl_starts = np.zeros(eval_unique_sids.size, dtype=np.int64)
            scen_pl_ends = np.zeros(eval_unique_sids.size, dtype=np.int64)

        sim_re_t, sim_off_ind_t, ref_re_t, ref_off_ind_t = map_batch_op(
            sim_x_t, sim_y_t, sim_h_t,
            ref_x_t, ref_y_t, ref_h_t, ref_v_t,
            len_t, wid_t,
            ev_idx_t, torch.from_numpy(ev_order),
            torch.from_numpy(scen_ev_starts), torch.from_numpy(scen_ev_ends),
            torch.from_numpy(re_x), torch.from_numpy(re_y),
            torch.from_numpy(re_lengths), torch.from_numpy(poly_pt_offsets),
            torch.from_numpy(pl_order),
            torch.from_numpy(scen_pl_starts), torch.from_numpy(scen_pl_ends),
            r_sim_use, 1e-3, 0.0, nw,
        )

        # 5. Displacement Error (ADE & minADE)
        ade_t, min_ade_t = disp_mt_op(sim_x_t, sim_y_t, ref_x_t, ref_y_t, ref_v_t, ev_idx_t, r_sim_use, nw)
        ade = ade_t.numpy()
        min_ade = min_ade_t.numpy()

        # TTC is computed only for vehicles (preserve 1D (N,) and 2D (N, 1) invariance)
        if is_vehicle is not None:
            eval_is_vehicle = np.asarray(is_vehicle)[eval_indices]
            ttc_valid = eval_ref_valid & eval_is_vehicle.reshape(-1, 1, 1).astype(bool)
        else:
            ttc_valid = eval_ref_valid

        # 6. Multi-threaded Histogram Log-Likelihoods (supports R_stored=1, R_effective=num_rollouts)
        hist_reduce_op = _WOSAC_HIST_REDUCE_CPU_OP
        if hist_reduce_op is not None:
            spd_v_t = torch.from_numpy(np.ascontiguousarray(speed_validity[:, 0, :], dtype=bool))
            acc_v_t = torch.from_numpy(np.ascontiguousarray(acceleration_validity[:, 0, :], dtype=bool))
            ref_v2_t = torch.from_numpy(np.ascontiguousarray(eval_ref_valid[:, 0, :], dtype=bool))
            ttc_v_t = torch.from_numpy(np.ascontiguousarray(ttc_valid[:, 0, :], dtype=bool))

            def _hist_ll_reduced(name: str, ref_t: torch.Tensor, sim_t: torch.Tensor, valid_t: torch.Tensor) -> np.ndarray:
                min_v, max_v, n_bins, smooth, indep = self._get_histogram_params(name)
                return hist_reduce_op(
                    ref_t, sim_t, valid_t, num_rollouts,
                    float(min_v), float(max_v), int(n_bins), float(smooth), bool(indep), nw,
                ).numpy()

            speed_log_ll = _hist_ll_reduced("linear_speed", ref_ls_t, sim_ls_t, spd_v_t)
            accel_log_ll = _hist_ll_reduced("linear_acceleration", ref_la_t, sim_la_t, acc_v_t)
            angular_speed_log_ll = _hist_ll_reduced("angular_speed", ref_as_t, sim_as_t, spd_v_t)
            angular_accel_log_ll = _hist_ll_reduced("angular_acceleration", ref_aa_t, sim_aa_t, acc_v_t)
            distance_to_nearest_object_log_ll = _hist_ll_reduced(
                "distance_to_nearest_object", ref_sd_t, sim_sd_t, ref_v2_t
            )
            time_to_collision_log_ll = _hist_ll_reduced("time_to_collision", ref_ttc_t, sim_ttc_t, ttc_v_t)
            distance_to_road_edge_log_ll = _hist_ll_reduced(
                "distance_to_road_edge", ref_re_t, sim_re_t, ref_v2_t
            )
        else:
            def _hist_ll(name: str, ref_t: torch.Tensor, sim_t: torch.Tensor) -> np.ndarray:
                min_v, max_v, n_bins, smooth, indep = self._get_histogram_params(name)
                return hist_mt_op(
                    ref_t, sim_t, num_rollouts,
                    float(min_v), float(max_v), int(n_bins), float(smooth), bool(indep), nw,
                ).numpy()

            linear_speed_ll = _hist_ll("linear_speed", ref_ls_t, sim_ls_t)
            linear_accel_ll = _hist_ll("linear_acceleration", ref_la_t, sim_la_t)
            angular_speed_ll = _hist_ll("angular_speed", ref_as_t, sim_as_t)
            angular_accel_ll = _hist_ll("angular_acceleration", ref_aa_t, sim_aa_t)
            dist_obj_ll = _hist_ll("distance_to_nearest_object", ref_sd_t, sim_sd_t)
            ttc_ll = _hist_ll("time_to_collision", ref_ttc_t, sim_ttc_t)
            dist_re_ll = _hist_ll("distance_to_road_edge", ref_re_t, sim_re_t)

            speed_log_ll = metrics._reduce_average_with_validity(linear_speed_ll, speed_validity[:, 0, :], axis=1)
            accel_log_ll = metrics._reduce_average_with_validity(linear_accel_ll, acceleration_validity[:, 0, :], axis=1)
            angular_speed_log_ll = metrics._reduce_average_with_validity(angular_speed_ll, speed_validity[:, 0, :], axis=1)
            angular_accel_log_ll = metrics._reduce_average_with_validity(
                angular_accel_ll, acceleration_validity[:, 0, :], axis=1
            )
            distance_to_nearest_object_log_ll = metrics._reduce_average_with_validity(
                dist_obj_ll, eval_ref_valid[:, 0, :], axis=1
            )
            time_to_collision_log_ll = metrics._reduce_average_with_validity(ttc_ll, ttc_valid[:, 0, :], axis=1)
            distance_to_road_edge_log_ll = metrics._reduce_average_with_validity(
                dist_re_ll, eval_ref_valid[:, 0, :], axis=1
            )

        # 7. Scenario-level collision & offroad Bernoulli log-likelihoods
        sim_coll_np = sim_coll_ind_t.numpy()
        ref_coll_np = ref_coll_ind_t.numpy()
        if identical_rollouts:
            sim_coll_full = np.broadcast_to(sim_coll_np, (E, num_rollouts))
            sim_num_collisions = sim_coll_np[:, 0].astype(np.float64)
        else:
            sim_coll_full = sim_coll_np
            sim_num_collisions = np.mean(sim_coll_np, axis=1)
        ref_num_collisions = np.mean(ref_coll_np, axis=1)
        collision_log_ll = estimators.log_likelihood_estimate_scenario_level(
            log_values=ref_coll_np[:, 0],
            sim_values=sim_coll_full,
            min_val=0.0,
            max_val=1.0,
            num_bins=2,
            use_bernoulli=True,
        )

        sim_off_np = sim_off_ind_t.numpy()
        ref_off_np = ref_off_ind_t.numpy()
        if identical_rollouts:
            sim_off_full = np.broadcast_to(sim_off_np, (E, num_rollouts))
            sim_num_offroad = sim_off_np[:, 0].astype(np.float64)
        else:
            sim_off_full = sim_off_np
            sim_num_offroad = np.mean(sim_off_np, axis=1)
        ref_num_offroad = np.mean(ref_off_np, axis=1)
        offroad_log_ll = estimators.log_likelihood_estimate_scenario_level(
            log_values=ref_off_np[:, 0],
            sim_values=sim_off_full,
            min_val=0.0,
            max_val=1.0,
            num_bins=2,
            use_bernoulli=True,
        )

        return _aggregate_scene_level_df(
            eval_unique_sids,
            ev_order,
            scen_ev_starts,
            scen_ev_ends,
            {
                "num_collisions_sim": sim_num_collisions,
                "num_collisions_ref": ref_num_collisions,
                "num_offroad_sim": sim_num_offroad,
                "num_offroad_ref": ref_num_offroad,
                "ade": ade,
                "min_ade": min_ade,
                "likelihood_linear_speed": speed_log_ll,
                "likelihood_linear_acceleration": accel_log_ll,
                "likelihood_angular_speed": angular_speed_log_ll,
                "likelihood_angular_acceleration": angular_accel_log_ll,
                "likelihood_distance_to_nearest_object": distance_to_nearest_object_log_ll,
                "likelihood_time_to_collision": time_to_collision_log_ll,
                "likelihood_collision_indication": collision_log_ll,
                "likelihood_distance_to_road_edge": distance_to_road_edge_log_ll,
                "likelihood_offroad_indication": offroad_log_ll,
            },
            self.metrics_config,
            index_dtype=scenario_ids.dtype,
        )

    def _compute_metrics_scene_df_fast_cuda(
        self,
        ground_truth_trajectories: Dict,
        simulated_trajectories: Dict,
        agent_state: Dict,
        road_edge_polylines: Dict,
        cuda_ops,
    ) -> pd.DataFrame:
        """Fused CUDA WOSAC interaction + road-edge batch engine overlapped with CPU kinematics/histograms."""
        (
            check_identical_op,
            kinematic_mt_op,
            _interaction_cpu_op,
            _map_cpu_op,
            disp_mt_op,
            hist_mt_op,
            pack_road_op,
            interaction_cuda_op,
            map_cuda_op,
            reduce_cuda_op,
            h2d_cuda_op,
        ) = cuda_ops

        assert np.array_equal(simulated_trajectories["id"][:, 0:1, 0], ground_truth_trajectories["id"]), (
            "Agent IDs don't match between simulated and ground truth trajectories"
        )

        eval_mask = np.asarray(ground_truth_trajectories["id"])[:, 0] >= 0
        eval_indices = np.flatnonzero(eval_mask).astype(np.int64, copy=False)
        E = int(eval_indices.size)
        if E == 0:
            return self._compute_metrics_scene_df(
                ground_truth_trajectories, simulated_trajectories, agent_state, road_edge_polylines
            )

        raw_sim_x = np.asarray(simulated_trajectories["x"])
        num_agents = int(raw_sim_x.shape[0])
        num_rollouts = int(raw_sim_x.shape[1])
        cpu_nw = max(1, min(os.cpu_count() or 1, 16))
        dev = torch.device(self.device)
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()

        sim_x, x_bcast = _unwrap_rollout_array(raw_sim_x, dtype=np.float32)
        sim_y, y_bcast = _unwrap_rollout_array(simulated_trajectories["y"], dtype=np.float32)
        sim_heading, h_bcast = _unwrap_rollout_array(simulated_trajectories["heading"], dtype=np.float32)
        ref_x = np.ascontiguousarray(ground_truth_trajectories["x"], dtype=np.float32)
        ref_y = np.ascontiguousarray(ground_truth_trajectories["y"], dtype=np.float32)
        ref_heading = np.ascontiguousarray(ground_truth_trajectories["heading"], dtype=np.float32)
        ref_valid_bool = np.ascontiguousarray(ground_truth_trajectories["valid"], dtype=bool)
        agent_length = np.ascontiguousarray(agent_state["length"], dtype=np.float32)
        agent_width = np.ascontiguousarray(agent_state["width"], dtype=np.float32)
        scenario_ids = np.asarray(ground_truth_trajectories["scenario_id"])
        sids_flat = scenario_ids.reshape(-1)
        is_vehicle = ground_truth_trajectories.get("is_vehicle")

        sim_x_t = torch.from_numpy(sim_x)
        sim_y_t = torch.from_numpy(sim_y)
        sim_h_t = torch.from_numpy(sim_heading)
        ref_x_t = torch.from_numpy(ref_x)
        ref_y_t = torch.from_numpy(ref_y)
        ref_h_t = torch.from_numpy(ref_heading)
        ref_v_t = torch.from_numpy(ref_valid_bool)
        len_t = torch.from_numpy(agent_length)
        wid_t = torch.from_numpy(agent_width)
        ev_idx_t = torch.from_numpy(eval_indices)

        if num_rollouts <= 1:
            identical_rollouts = False
        elif x_bcast and y_bcast and h_bcast:
            identical_rollouts = True
        else:
            x_eq = x_bcast or bool(check_identical_op(sim_x_t, sim_x_t, sim_x_t, cpu_nw))
            y_eq = y_bcast or (x_eq and bool(check_identical_op(sim_y_t, sim_y_t, sim_y_t, cpu_nw)))
            h_eq = h_bcast or bool(check_identical_op(sim_h_t, sim_h_t, sim_h_t, cpu_nw))
            identical_rollouts = bool(x_eq and y_eq and h_eq)
            if not identical_rollouts:
                if h_eq and sim_h_t.size(1) > 1:
                    sim_h_t = sim_h_t[:, :1, :].contiguous()
                if x_bcast:
                    sim_x_t = sim_x_t.expand(num_agents, num_rollouts, sim_x_t.size(2)).contiguous()
                if y_bcast:
                    sim_y_t = sim_y_t.expand(num_agents, num_rollouts, sim_y_t.size(2)).contiguous()
        r_sim_use = 1 if identical_rollouts else num_rollouts

        # Scenario grouping (exact same stable grouping as CPU path)
        sids_i64 = np.asarray(sids_flat, dtype=np.int64)
        ag_order = np.argsort(sids_i64, kind="stable").astype(np.int64, copy=False)
        ag_sorted = sids_i64[ag_order]
        ag_splits = np.flatnonzero(ag_sorted[1:] != ag_sorted[:-1]) + 1
        scen_ag_starts = np.concatenate(([0], ag_splits)).astype(np.int64, copy=False)
        scen_ag_ends = np.concatenate((ag_splits, [num_agents])).astype(np.int64, copy=False)
        has_large_scen = bool((scen_ag_ends - scen_ag_starts).max() > 128) if scen_ag_starts.size > 0 else False
        eval_to_result = np.full(num_agents, -1, dtype=np.int64)
        eval_to_result[eval_indices] = np.arange(E, dtype=np.int64)

        eval_sids_i64 = sids_i64[eval_indices]
        ev_order = np.argsort(eval_sids_i64, kind="stable").astype(np.int64, copy=False)
        ev_sorted = eval_sids_i64[ev_order]
        ev_splits = np.flatnonzero(ev_sorted[1:] != ev_sorted[:-1]) + 1
        scen_ev_starts = np.concatenate(([0], ev_splits)).astype(np.int64, copy=False)
        scen_ev_ends = np.concatenate((ev_splits, [E])).astype(np.int64, copy=False)
        eval_unique_sids = ev_sorted[scen_ev_starts]
        eval_scen_ids = np.searchsorted(eval_unique_sids, eval_sids_i64).astype(np.int32, copy=False)

        re_lengths = np.ascontiguousarray(road_edge_polylines["lengths"], dtype=np.int64)
        re_sids_i64 = np.asarray(road_edge_polylines["scenario_id"], dtype=np.int64).reshape(-1)
        re_x = np.ascontiguousarray(road_edge_polylines["x"], dtype=np.float32)
        re_y = np.ascontiguousarray(road_edge_polylines["y"], dtype=np.float32)
        if re_lengths.size > 0:
            poly_pt_offsets = np.empty(re_lengths.size, dtype=np.int64)
            poly_pt_offsets[0] = 0
            if re_lengths.size > 1:
                np.cumsum(re_lengths[:-1], out=poly_pt_offsets[1:])
            pl_order = np.argsort(re_sids_i64, kind="stable").astype(np.int64, copy=False)
            pl_sorted = re_sids_i64[pl_order]
            scen_pl_starts = np.searchsorted(pl_sorted, eval_unique_sids, side="left").astype(np.int64, copy=False)
            scen_pl_ends = np.searchsorted(pl_sorted, eval_unique_sids, side="right").astype(np.int64, copy=False)
        else:
            poly_pt_offsets = np.empty(0, dtype=np.int64)
            pl_order = np.empty(0, dtype=np.int64)
            scen_pl_starts = np.zeros(eval_unique_sids.size, dtype=np.int64)
            scen_pl_ends = np.zeros(eval_unique_sids.size, dtype=np.int64)

        packed_segs = pack_road_op(
            torch.from_numpy(re_x), torch.from_numpy(re_y),
            torch.from_numpy(re_lengths), torch.from_numpy(poly_pt_offsets),
            torch.from_numpy(pl_order),
            torch.from_numpy(scen_pl_starts), torch.from_numpy(scen_pl_ends),
            1e-3,
        )

        def _to_gpu(t: torch.Tensor) -> torch.Tensor:
            if h2d_cuda_op is not None and t.numel() * t.element_size() >= 4 * 1024 * 1024:
                return h2d_cuda_op(t, int(dev_idx), int(cpu_nw))
            return t.to(dev, non_blocking=True)

        # Upload inputs to GPU (pipelined pinned DMA for large tensors; R=1 zero-copy when collapsed)
        sx_up = sim_x_t[:, :1, :].contiguous() if (identical_rollouts and sim_x_t.size(1) > 1) else sim_x_t
        sy_up = sim_y_t[:, :1, :].contiguous() if (identical_rollouts and sim_y_t.size(1) > 1) else sim_y_t
        sh_up = sim_h_t[:, :1, :].contiguous() if (identical_rollouts and sim_h_t.size(1) > 1) else sim_h_t
        sim_x_g = _to_gpu(sx_up)
        sim_y_g = _to_gpu(sy_up)
        sim_h_g = _to_gpu(sh_up)
        ref_x_g = _to_gpu(ref_x_t)
        ref_y_g = _to_gpu(ref_y_t)
        ref_h_g = _to_gpu(ref_h_t)
        ref_v_g = _to_gpu(ref_v_t)
        len_g = len_t.to(dev, non_blocking=True)
        wid_g = wid_t.to(dev, non_blocking=True)
        ag_ord_g = torch.from_numpy(ag_order).to(dev, non_blocking=True)
        sag_s_g = torch.from_numpy(scen_ag_starts).to(dev, non_blocking=True)
        sag_e_g = torch.from_numpy(scen_ag_ends).to(dev, non_blocking=True)
        ev2res_g = torch.from_numpy(eval_to_result).to(dev, non_blocking=True)
        empty_v_g = torch.empty((0,), dtype=torch.bool, device=dev)

        sim_sd_g, sim_coll_g, sim_ttc_g = interaction_cuda_op(
            sim_x_g, sim_y_g, sim_h_g, empty_v_g, len_g, wid_g,
            ag_ord_g, sag_s_g, sag_e_g, ev2res_g, ref_v_g,
            E, r_sim_use, 0.7, 0.1, has_large_scen,
        )
        ref_sd_g, ref_coll_g, ref_ttc_g = interaction_cuda_op(
            ref_x_g, ref_y_g, ref_h_g, ref_v_g, len_g, wid_g,
            ag_ord_g, sag_s_g, sag_e_g, ev2res_g, ref_v_g,
            E, 1, 0.7, 0.1, has_large_scen,
        )

        ev_idx_g = ev_idx_t.to(dev, non_blocking=True)
        ev_scen_g = torch.from_numpy(eval_scen_ids).to(dev, non_blocking=True)
        packed_segs_g = [t.to(dev, non_blocking=True) for t in packed_segs]
        sim_re_g, sim_off_g, ref_re_g, ref_off_g = map_cuda_op(
            sim_x_g, sim_y_g, sim_h_g,
            ref_x_g, ref_y_g, ref_h_g, ref_v_g,
            len_g, wid_g, ev_idx_g, ev_scen_g,
            *packed_segs_g,
            r_sim_use, 0.0,
        )

        if reduce_cuda_op is not None:
            # Full-GPU kinematics + ADE/minADE + 7x histogram LL + 2x Bernoulli -> ONE ~150 KB D2H copy!
            _hist_names = (
                "linear_speed",
                "linear_acceleration",
                "angular_speed",
                "angular_acceleration",
                "distance_to_nearest_object",
                "time_to_collision",
                "distance_to_road_edge",
            )
            h_min, h_max, h_bins, h_smooth, h_indep = [], [], [], [], []
            for _hn in _hist_names:
                _mv, _xv, _nb, _sm, _ind = self._get_histogram_params(_hn)
                h_min.append(float(_mv))
                h_max.append(float(_xv))
                h_bins.append(int(_nb))
                h_smooth.append(float(_sm))
                h_indep.append(1 if bool(_ind) else 0)
            if is_vehicle is not None:
                ev_is_veh_g = torch.from_numpy(
                    np.ascontiguousarray(np.asarray(is_vehicle)[eval_indices].reshape(-1), dtype=bool)
                ).to(dev, non_blocking=True)
            else:
                ev_is_veh_g = torch.empty((0,), dtype=torch.bool, device=dev)

            out_mat_np = reduce_cuda_op(
                sim_x_g, sim_y_g, sim_h_g,
                ref_x_g, ref_y_g, ref_h_g, ref_v_g,
                ev_idx_g, ev_is_veh_g,
                sim_sd_g, ref_sd_g, sim_ttc_g, ref_ttc_g, sim_re_g, ref_re_g,
                sim_coll_g, ref_coll_g, sim_off_g, ref_off_g,
                r_sim_use, num_rollouts, 0.1,
                h_min, h_max, h_bins, h_smooth, h_indep,
            ).cpu().numpy()

            ade = out_mat_np[0]
            min_ade = out_mat_np[1]
            speed_log_ll = out_mat_np[2]
            accel_log_ll = out_mat_np[3]
            angular_speed_log_ll = out_mat_np[4]
            angular_accel_log_ll = out_mat_np[5]
            distance_to_nearest_object_log_ll = out_mat_np[6]
            time_to_collision_log_ll = out_mat_np[7]
            distance_to_road_edge_log_ll = out_mat_np[8]
            sim_num_collisions = out_mat_np[9]
            ref_num_collisions = out_mat_np[10]
            collision_log_ll = out_mat_np[11]
            sim_num_offroad = out_mat_np[12]
            ref_num_offroad = out_mat_np[13]
            offroad_log_ll = out_mat_np[14]
        else:
            # Overlap CPU kinematics, ADE/minADE, and kinematic histograms while GPU runs interaction + map!
            sim_ls_t, sim_la_t, sim_as_t, sim_aa_t = kinematic_mt_op(
                sim_x_t, sim_y_t, sim_h_t, ev_idx_t, r_sim_use, 0.1, cpu_nw
            )
            ref_ls_t, ref_la_t, ref_as_t, ref_aa_t = kinematic_mt_op(
                ref_x_t, ref_y_t, ref_h_t, ev_idx_t, 1, 0.1, cpu_nw
            )
            eval_ref_valid = ref_valid_bool[eval_indices]
            speed_validity, acceleration_validity = metrics.compute_kinematic_validity(eval_ref_valid)
            ade_t, min_ade_t = disp_mt_op(sim_x_t, sim_y_t, ref_x_t, ref_y_t, ref_v_t, ev_idx_t, r_sim_use, cpu_nw)
            ade = ade_t.numpy()
            min_ade = min_ade_t.numpy()

            def _hist_ll(name: str, ref_t: torch.Tensor, sim_t: torch.Tensor) -> np.ndarray:
                min_v, max_v, n_bins, smooth, indep = self._get_histogram_params(name)
                return hist_mt_op(
                    ref_t, sim_t, num_rollouts,
                    float(min_v), float(max_v), int(n_bins), float(smooth), bool(indep), cpu_nw,
                ).numpy()

            linear_speed_ll = _hist_ll("linear_speed", ref_ls_t, sim_ls_t)
            linear_accel_ll = _hist_ll("linear_acceleration", ref_la_t, sim_la_t)
            angular_speed_ll = _hist_ll("angular_speed", ref_as_t, sim_as_t)
            angular_accel_ll = _hist_ll("angular_acceleration", ref_aa_t, sim_aa_t)

            # Retrieve compact GPU interaction & map outputs
            sim_sd_t = sim_sd_g.cpu()
            sim_coll_ind_t = sim_coll_g.cpu()
            sim_ttc_t = sim_ttc_g.cpu()
            ref_sd_t = ref_sd_g.cpu()
            ref_coll_ind_t = ref_coll_g.cpu()
            ref_ttc_t = ref_ttc_g.cpu()
            sim_re_t = sim_re_g.cpu()
            sim_off_ind_t = sim_off_g.cpu()
            ref_re_t = ref_re_g.cpu()
            ref_off_ind_t = ref_off_g.cpu()

            dist_obj_ll = _hist_ll("distance_to_nearest_object", ref_sd_t, sim_sd_t)
            ttc_ll = _hist_ll("time_to_collision", ref_ttc_t, sim_ttc_t)
            dist_re_ll = _hist_ll("distance_to_road_edge", ref_re_t, sim_re_t)

            speed_log_ll = metrics._reduce_average_with_validity(linear_speed_ll, speed_validity[:, 0, :], axis=1)
            accel_log_ll = metrics._reduce_average_with_validity(linear_accel_ll, acceleration_validity[:, 0, :], axis=1)
            angular_speed_log_ll = metrics._reduce_average_with_validity(angular_speed_ll, speed_validity[:, 0, :], axis=1)
            angular_accel_log_ll = metrics._reduce_average_with_validity(
                angular_accel_ll, acceleration_validity[:, 0, :], axis=1
            )
            distance_to_nearest_object_log_ll = metrics._reduce_average_with_validity(
                dist_obj_ll, eval_ref_valid[:, 0, :], axis=1
            )
            if is_vehicle is not None:
                eval_is_vehicle = np.asarray(is_vehicle)[eval_indices]
                ttc_valid = eval_ref_valid & eval_is_vehicle.reshape(-1, 1, 1).astype(bool)
            else:
                ttc_valid = eval_ref_valid
            time_to_collision_log_ll = metrics._reduce_average_with_validity(ttc_ll, ttc_valid[:, 0, :], axis=1)
            distance_to_road_edge_log_ll = metrics._reduce_average_with_validity(
                dist_re_ll, eval_ref_valid[:, 0, :], axis=1
            )

            sim_coll_np = sim_coll_ind_t.numpy()
            ref_coll_np = ref_coll_ind_t.numpy()
            if identical_rollouts:
                sim_coll_full = np.broadcast_to(sim_coll_np, (E, num_rollouts))
                sim_num_collisions = sim_coll_np[:, 0].astype(np.float64)
            else:
                sim_coll_full = sim_coll_np
                sim_num_collisions = np.mean(sim_coll_np, axis=1)
            ref_num_collisions = np.mean(ref_coll_np, axis=1)
            collision_log_ll = estimators.log_likelihood_estimate_scenario_level(
                log_values=ref_coll_np[:, 0],
                sim_values=sim_coll_full,
                min_val=0.0,
                max_val=1.0,
                num_bins=2,
                use_bernoulli=True,
            )

            sim_off_np = sim_off_ind_t.numpy()
            ref_off_np = ref_off_ind_t.numpy()
            if identical_rollouts:
                sim_off_full = np.broadcast_to(sim_off_np, (E, num_rollouts))
                sim_num_offroad = sim_off_np[:, 0].astype(np.float64)
            else:
                sim_off_full = sim_off_np
                sim_num_offroad = np.mean(sim_off_np, axis=1)
            ref_num_offroad = np.mean(ref_off_np, axis=1)
            offroad_log_ll = estimators.log_likelihood_estimate_scenario_level(
                log_values=ref_off_np[:, 0],
                sim_values=sim_off_full,
                min_val=0.0,
                max_val=1.0,
                num_bins=2,
                use_bernoulli=True,
            )

        return _aggregate_scene_level_df(
            eval_unique_sids,
            ev_order,
            scen_ev_starts,
            scen_ev_ends,
            {
                "num_collisions_sim": sim_num_collisions,
                "num_collisions_ref": ref_num_collisions,
                "num_offroad_sim": sim_num_offroad,
                "num_offroad_ref": ref_num_offroad,
                "ade": ade,
                "min_ade": min_ade,
                "likelihood_linear_speed": speed_log_ll,
                "likelihood_linear_acceleration": accel_log_ll,
                "likelihood_angular_speed": angular_speed_log_ll,
                "likelihood_angular_acceleration": angular_accel_log_ll,
                "likelihood_distance_to_nearest_object": distance_to_nearest_object_log_ll,
                "likelihood_time_to_collision": time_to_collision_log_ll,
                "likelihood_collision_indication": collision_log_ll,
                "likelihood_distance_to_road_edge": distance_to_road_edge_log_ll,
                "likelihood_offroad_indication": offroad_log_ll,
            },
            self.metrics_config,
            index_dtype=scenario_ids.dtype,
        )

    def _quick_sanity_check(self, gt_trajectories, simulated_trajectories, agent_idx=None, max_agents_to_plot=10):
        if agent_idx is None:
            agent_indices = range(np.clip(simulated_trajectories["x"].shape[0], 1, max_agents_to_plot))

        else:
            agent_indices = [agent_idx]

        for agent_idx in agent_indices:
            valid_mask = gt_trajectories["valid"][agent_idx, 0, :] == 1
            invalid_mask = ~valid_mask

            last_valid_idx = np.where(valid_mask)[0][-1] if valid_mask.any() else 0
            goal_x = gt_trajectories["x"][agent_idx, 0, last_valid_idx]
            goal_y = gt_trajectories["y"][agent_idx, 0, last_valid_idx]
            goal_radius = 2.0  # Note: Hardcoded here; ideally pass from config

            fig, axs = plt.subplots(1, 3, figsize=(12, 4))

            axs[0].set_title(f"Simulated rollouts (x, y) for agent id: {simulated_trajectories['id'][agent_idx, 0][0]}")

            for i in range(self.num_rollouts):
                # Sample random color for each rollout
                color = plt.cm.tab20(i % 20)
                axs[0].scatter(
                    simulated_trajectories["x"][agent_idx, i, :],
                    simulated_trajectories["y"][agent_idx, i, :],
                    alpha=0.1,
                    color=color,
                )

            axs[1].set_title(
                f"Simulated rollouts (x, y) and GT; agent id: {simulated_trajectories['id'][agent_idx, 0][0]}"
            )

            axs[1].scatter(
                simulated_trajectories["x"][agent_idx, :, valid_mask],
                simulated_trajectories["y"][agent_idx, :, valid_mask],
                color="b",
                alpha=0.1,
                zorder=4,
            )

            axs[1].scatter(
                gt_trajectories["x"][agent_idx, 0, valid_mask],
                gt_trajectories["y"][agent_idx, 0, valid_mask],
                color="g",
                label="Ground truth",
                alpha=0.5,
            )

            axs[1].scatter(
                gt_trajectories["x"][agent_idx, 0, 0],
                gt_trajectories["y"][agent_idx, 0, 0],
                color="darkgreen",
                marker="*",
                s=200,
                label="Log start",
                zorder=5,
                alpha=0.5,
            )
            axs[1].scatter(
                simulated_trajectories["x"][agent_idx, :, 0],
                simulated_trajectories["y"][agent_idx, :, 0],
                color="darkblue",
                marker="*",
                s=200,
                label="Agent start",
                zorder=5,
                alpha=0.5,
            )

            circle = plt.Circle(
                (goal_x, goal_y),
                goal_radius,
                color="g",
                fill=False,
                linewidth=2,
                linestyle="--",
                label=f"Goal radius ({goal_radius}m)",
                zorder=0,
            )
            axs[1].add_patch(circle)

            axs[1].set_xlabel("x")
            axs[1].set_ylabel("y")
            axs[1].legend()
            axs[1].set_aspect("equal", adjustable="datalim")

            axs[2].set_title(f"Heading timeseries for agent ID: {simulated_trajectories['id'][agent_idx, 0][0]}")
            time_steps = list(range(self.sim_steps))
            for r in range(self.num_rollouts):
                axs[2].plot(
                    time_steps,
                    simulated_trajectories["heading"][agent_idx, r, :],
                    color="b",
                    alpha=0.1,
                    label="Simulated" if r == 0 else "",
                )
            axs[2].plot(time_steps, gt_trajectories["heading"][agent_idx, 0, :], color="g", label="Ground truth")

            if invalid_mask.any():
                invalid_timesteps = np.where(invalid_mask)[0]
                axs[2].scatter(
                    invalid_timesteps,
                    gt_trajectories["heading"][agent_idx, 0, invalid_mask],
                    color="r",
                    marker="^",
                    s=100,
                    label="Invalid",
                    zorder=6,
                    edgecolors="darkred",
                    linewidths=1,
                )

            axs[2].set_xlabel("Time step")
            axs[2].legend()

            plt.tight_layout()

            plt.savefig(f"trajectory_comparison_agent_{agent_idx}.png")


class HumanReplayEvaluator:
    """Evaluates policies against human replays in PufferDrive."""

    def __init__(self, config: Dict):
        self.config = config
        self.sim_steps = 91 - self.config["env"]["init_steps"]

    def rollout(self, args, puffer_env, policy):
        """Roll out policy in env with human replays. Store statistics.

        In human replay mode, only the SDC (self-driving car) is controlled by the policy
        while all other agents replay their human trajectories. This tests how compatible
        the policy is with (static) human partners.

        Args:
            args: Config dict with train settings (device, use_rnn, etc.)
            puffer_env: PufferLib environment wrapper
            policy: Trained policy to evaluate

        Returns:
            dict: Aggregated metrics including:
                - avg_collisions_per_agent: Average collisions per agent
                - avg_offroad_per_agent: Average offroad events per agent
        """
        import numpy as np
        import torch
        import pufferlib

        num_agents = puffer_env.observation_space.shape[0]
        device = resolve_device(args["train"]["device"], workload="ppo_inference")

        obs, info = puffer_env.reset()
        state = {}
        if args["train"]["use_rnn"]:
            state = dict(
                lstm_h=torch.zeros(num_agents, policy.hidden_size, device=device),
                lstm_c=torch.zeros(num_agents, policy.hidden_size, device=device),
            )

        for time_idx in range(self.sim_steps):
            # Step policy
            with torch.no_grad():
                ob_tensor = torch.as_tensor(obs).to(device)
                logits, value = policy.forward_eval(ob_tensor, state)
                action, logprob, _ = pufferlib.pytorch.sample_logits(logits)
                action_np = action.cpu().numpy().reshape(puffer_env.action_space.shape)

            if isinstance(logits, torch.distributions.Normal):
                action_np = np.clip(action_np, puffer_env.action_space.low, puffer_env.action_space.high)

            obs, rewards, dones, truncs, info_list = puffer_env.step(action_np)

            if len(info_list) > 0:  # Happens at the end of episode
                results = info_list[0]
                return results
