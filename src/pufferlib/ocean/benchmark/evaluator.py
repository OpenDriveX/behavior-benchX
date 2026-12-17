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
from pufferlib.hardware import is_auto, resolve_device, resolve_num_workers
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

        trajectories = {
            "x": np.zeros((num_agents, self.num_rollouts, self.sim_steps), dtype=np.float32),
            "y": np.zeros((num_agents, self.num_rollouts, self.sim_steps), dtype=np.float32),
            "z": np.zeros((num_agents, self.num_rollouts, self.sim_steps), dtype=np.float32),
            "heading": np.zeros((num_agents, self.num_rollouts, self.sim_steps), dtype=np.float32),
            "id": np.zeros((num_agents, self.num_rollouts, self.sim_steps), dtype=np.int32),
        }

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
                # Get global state
                agent_state = driver.get_global_agent_state()
                trajectories["x"][:, rollout_idx, time_idx] = agent_state["x"]
                trajectories["y"][:, rollout_idx, time_idx] = agent_state["y"]
                trajectories["z"][:, rollout_idx, time_idx] = agent_state["z"]
                trajectories["heading"][:, rollout_idx, time_idx] = agent_state["heading"]
                trajectories["id"][:, rollout_idx, time_idx] = agent_state["id"]

                # Step policy
                with torch.no_grad():
                    ob_tensor = torch.as_tensor(obs).to(device)
                    logits, value = policy.forward_eval(ob_tensor, state)
                    action, logprob, _ = pufferlib.pytorch.sample_logits(logits)
                    action_np = action.cpu().numpy().reshape(puffer_env.action_space.shape)

                if isinstance(logits, torch.distributions.Normal):
                    action_np = np.clip(action_np, puffer_env.action_space.low, puffer_env.action_space.high)

                obs, _, _, _, _ = puffer_env.step(action_np)

        return trajectories

    def _resolve_metric_workers(self, num_unique_scenarios: int, num_rollouts: int, num_workers=None) -> int:
        req = self._raw_num_workers if num_workers is None else num_workers
        if num_unique_scenarios <= 1:
            return 1
        if str(self.device).strip().lower().startswith("cuda"):
            return 1
        if not is_auto(req):
            return max(1, min(resolve_num_workers(req, workload="wosac_metrics"), num_unique_scenarios))
        # Under "auto", amortize spawn startup only when scenario * rollout work warrants multiprocessing
        if num_unique_scenarios < 4 or (num_unique_scenarios * max(1, num_rollouts)) < 32:
            return 1
        target = resolve_num_workers(
            "auto",
            workload="wosac_metrics",
            device="cpu",
            num_items=num_unique_scenarios,
        )
        return max(1, min(target, num_unique_scenarios))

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
        num_rollouts = int(simulated_trajectories["x"].shape[1])
        effective_workers = self._resolve_metric_workers(num_unique, num_rollouts, num_workers=num_workers)
        self.resolved_num_workers = effective_workers

        if effective_workers <= 1:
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
                scene_level_results = pd.concat(non_empty, axis=0).sort_index() if non_empty else pd.DataFrame()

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
            ttc_valid = eval_ref_valid & eval_is_vehicle[..., None].astype(bool)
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
