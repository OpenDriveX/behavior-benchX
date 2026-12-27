# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Map evaluator for trajectory planners."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import functools
import logging
import math
import multiprocessing as mp
import os
import pickle
import sys
import time
import glob as globlib
from dataclasses import dataclass
from typing import Optional, List, Callable, Dict, Any, Union

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import rich
import rich.box
from rich.table import Table
from rich.console import Console

from pufferlib.planning.base import BasePlanner
from pufferlib.planning.idm import IDMPlanner
from pufferlib.planning.constant_velocity import ConstantVelocityPlanner
from pufferlib.planning.expert import ExpertPlanner
from pufferlib.planning.pdm import PDMPlanner
from pufferlib.ocean.drive.drive import Drive
from pufferlib.ocean.drive import binding
from pufferlib.viz import plot_simulator_state, VizConfig, compute_axis_limits_for_ego_and_goal

from .config import EvaluatorConfig, ActionConfig
from .collision_classifier import CollisionType, classify_collision, is_at_fault
from .metrics import MapMetrics, MetricsWriter
from .uncertainty import compute_aleatoric, compute_epistemic, PolicyEnsemble, plot_uncertainty_correlation

log = logging.getLogger("evaluator")


# Type aliases for planner factory functions
EgoPlannerFactory = Callable[[Drive, ActionConfig, Optional[BasePlanner], int], BasePlanner]
OtherPlannerFactory = Callable[[Drive, ActionConfig, int], BasePlanner]

_WORKER_THREAD_ENV_KEYS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

_WORKER_EVALUATOR: Optional["Evaluator"] = None


def _evaluator_worker_init(
    config: EvaluatorConfig,
    ego_planner_factory: EgoPlannerFactory,
    other_planner_factory: OtherPlannerFactory,
) -> None:
    """Initialize one spawned worker process with single-threaded native BLAS/OpenMP."""
    global _WORKER_EVALUATOR
    for key in _WORKER_THREAD_ENV_KEYS:
        os.environ[key] = "1"
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            torch_mod.set_num_threads(1)
        except Exception:
            pass
    _WORKER_EVALUATOR = Evaluator(config, ego_planner_factory, other_planner_factory)


def _evaluator_worker_run(task: tuple[int, int, int]):
    """Evaluate one map in a spawned worker process and return deterministic payload."""
    assert _WORKER_EVALUATOR is not None
    map_idx, map_id, ego_idx = task
    ev = _WORKER_EVALUATOR
    ev._step_aleatoric_all.clear()
    ev._step_epistemic_all.clear()
    ev._step_value_variance_all.clear()
    ev._step_rewards_all.clear()
    ev._hybrid_map_data.clear()

    res = ev._evaluate_map(map_idx, map_id, ego_agent_idx=ego_idx)
    if res is None:
        metrics, snapshots = None, []
    else:
        metrics, snapshots = res

    step_unc = (
        list(ev._step_aleatoric_all),
        list(ev._step_epistemic_all),
        list(ev._step_value_variance_all),
        list(ev._step_rewards_all),
    )
    hybrid_entries = list(ev._hybrid_map_data)
    return map_idx, metrics, snapshots, step_unc, hybrid_entries


class _SubDriveView:
    """Lightweight non-owning 1-env Drive view over a sub-env in a batched Drive.

    Exposes a real 1-env C ``VecEnv*`` handle as ``self.c_envs`` (via
    ``binding.vec_create_subview_handles``) and zero-copy NumPy slices of the
    parent batched Drive's buffers so unmodified single-agent planners (including
    custom external models calling ``env.get_state()`` or ``binding.vec_*``)
    run transparently inside a multi-map wavefront batch.
    """

    def __init__(
        self,
        parent: Drive,
        sub_handle: int,
        sub_cap: Any,
        env_idx: int,
        human_agent_idx: int = 0,
    ):
        self._parent = parent
        self._sub_cap = sub_cap
        self.c_envs = sub_handle
        self.num_envs = 1
        self.num_maps = 1
        cur = int(parent.agent_offsets[env_idx])
        nxt = int(parent.agent_offsets[env_idx + 1])
        self._agent_start = cur
        self._agent_end = nxt
        self.num_agents = nxt - cur
        self.agent_offsets = [0, self.num_agents]
        self.map_id = int(parent.map_ids[env_idx])
        self.map_ids = [self.map_id]
        self.human_agent_idx = int(human_agent_idx)
        self.observations = parent.observations[cur:nxt]
        self.actions = parent.actions[cur:nxt]
        self.rewards = parent.rewards[cur:nxt]
        self.terminals = parent.terminals[cur:nxt]
        self.truncations = parent.truncations[cur:nxt]
        self.masks = parent.masks[cur:nxt]
        self.reward_components = parent.reward_components[cur:nxt]
        self.reward_components_raw = parent.reward_components_raw[cur:nxt]
        self.tick = 0

    def __getattr__(self, name: str):
        return getattr(self._parent, name)

    def get_state(self):
        return binding.vec_get(self.c_envs)

    def get_agent_log(self, agent_idx: int = 0):
        return binding.vec_get_agent_log(self.c_envs, agent_idx)

    def get_episode_log(self):
        lg = binding.vec_log(self.c_envs, 1)
        return lg if lg else {}

    def create_snapshot(self, include_obs: bool = True):
        if include_obs:
            return binding.vec_create_snapshot(self.c_envs)
        return binding.vec_create_snapshot(self.c_envs, 0)

    def restore_snapshot(self, snapshot):
        binding.vec_restore_snapshot(self.c_envs, snapshot)

    def free_snapshot(self, snapshot):
        binding.vec_free_snapshot(snapshot)

    def set_goals(self, agent_indices, goal_xs, goal_ys):
        binding.vec_set_goals(self.c_envs, list(agent_indices), list(goal_xs), list(goal_ys))

    def set_positions(self, agent_indices, xs, ys, headings):
        binding.vec_set_positions(self.c_envs, list(agent_indices), list(xs), list(ys), list(headings))

    def get_global_agent_state(self):
        n = self.num_agents
        states = {
            "x": np.zeros(n, dtype=np.float32),
            "y": np.zeros(n, dtype=np.float32),
            "z": np.zeros(n, dtype=np.float32),
            "heading": np.zeros(n, dtype=np.float32),
            "id": np.zeros(n, dtype=np.int32),
            "length": np.zeros(n, dtype=np.float32),
            "width": np.zeros(n, dtype=np.float32),
            "type": np.zeros(n, dtype=np.int32),
        }
        binding.vec_get_global_agent_state(
            self.c_envs,
            states["x"], states["y"], states["z"], states["heading"],
            states["id"], states["length"], states["width"], states["type"],
        )
        return states

    def close(self):
        # Parent batched Drive owns the underlying C environments.
        pass


def _is_factory_spawn_safe(factory: Any) -> bool:
    """Return False if ``factory`` cannot be imported in a ``spawn`` child process."""
    fn = factory.func if isinstance(factory, functools.partial) else factory
    mod = getattr(fn, "__module__", None)
    if mod == "__main__":
        return False
    return True


_C_NATIVE_TRAFFIC_PLANS = (IDMPlanner.plan, ConstantVelocityPlanner.plan, ExpertPlanner.plan)
_DETECT_UNSHARED_SKIP_TYPES = (
    int, float, bool, str, bytes, bytearray, np.ndarray, np.generic,
    Drive, _SubDriveView, ActionConfig,
)


def _detect_unshared_torch_module_info(p0: Any, p1: Any, *, max_depth: int = 3) -> tuple[int, bool]:
    """Return ``(total_bytes, has_cuda)`` for distinct torch.nn.Module instances across two planners.

    Recursively inspects attributes and containers up to ``max_depth`` (catching wrapped
    runners such as ``ClassicObsView`` or ``planner.runner.model``) while returning
    ``(0, False)`` whenever both planners share the same model/runner instance.
    """
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return 0, False
    nn_mod = getattr(torch_mod, "nn", None)
    module_cls = getattr(nn_mod, "Module", None)
    if module_cls is None:
        return 0, False

    total_bytes = 0
    has_cuda = False
    seen_mod_ids: set[int] = set()
    visited_pairs: set[tuple[int, int]] = set()
    skip_types = _DETECT_UNSHARED_SKIP_TYPES

    def _walk(a: Any, b: Any, depth: int) -> None:
        nonlocal total_bytes, has_cuda
        if a is b or a is None or b is None or depth < 0:
            return
        if isinstance(a, skip_types) or isinstance(b, skip_types):
            return
        pair_key = (id(a), id(b))
        if pair_key in visited_pairs:
            return
        visited_pairs.add(pair_key)

        if isinstance(a, module_cls) and isinstance(b, module_cls):
            if id(a) not in seen_mod_ids:
                seen_mod_ids.add(id(a))
                try:
                    for param in a.parameters():
                        total_bytes += int(param.numel()) * int(param.element_size())
                        if param.is_cuda:
                            has_cuda = True
                    for buf in a.buffers():
                        total_bytes += int(buf.numel()) * int(buf.element_size())
                        if buf.is_cuda:
                            has_cuda = True
                except Exception:
                    total_bytes += 64 * 1024 * 1024
            return

        if depth == 0:
            return
        if isinstance(a, dict) and isinstance(b, dict):
            for k, va in a.items():
                if k in b:
                    _walk(va, b[k], depth - 1)
            return
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            for va, vb in zip(a, b):
                _walk(va, vb, depth - 1)
            return
        try:
            da = vars(a)
            db = vars(b)
        except TypeError:
            return
        for k, va in da.items():
            if k in db:
                _walk(va, db[k], depth - 1)

    _walk(p0, p1, max_depth)
    return total_bytes, has_cuda


def _detect_unshared_torch_module_bytes(p0: Any, p1: Any) -> int:
    """Return total parameter bytes of any distinct torch.nn.Module allocated per planner."""
    total_bytes, _ = _detect_unshared_torch_module_info(p0, p1)
    return total_bytes


class ActionConverter:
    """Handles conversion between continuous and discrete action spaces."""

    def __init__(self, config: ActionConfig):
        self.config = config
        self._neutral_idx = self.to_index(config.neutral_action)

    def to_index(self, action: np.ndarray) -> int:
        """Convert single continuous action to discrete index."""
        accel_idx = int(np.argmin(np.abs(self.config.accel_values - action[0])))
        steer_idx = int(np.argmin(np.abs(self.config.steer_values - action[1])))
        return accel_idx * len(self.config.steer_values) + steer_idx

    def to_index_batch(self, actions: np.ndarray) -> np.ndarray:
        """Convert batch of continuous actions to discrete indices."""
        accel_idx = np.argmin(
            np.abs(self.config.accel_values[None, :] - actions[:, 0:1]), axis=1
        )
        steer_idx = np.argmin(
            np.abs(self.config.steer_values[None, :] - actions[:, 1:2]), axis=1
        )
        return (accel_idx * len(self.config.steer_values) + steer_idx).astype(np.int32)

    @property
    def neutral_index(self) -> int:
        """Return discrete index for neutral action."""
        return self._neutral_idx


@dataclass
class MapContext:
    """Holds all state for evaluation on a single map."""

    map_idx: int
    map_id: int
    env: Drive
    planners: List[BasePlanner]
    converter: ActionConverter
    output_dir: str
    config: EvaluatorConfig
    metrics: MapMetrics
    step_idx: int = 0
    done: bool = False
    axis_limits: Optional[tuple] = None


class _RunningScalarStats:
    """O(1) incremental Welford mean/std/min/max accumulator (exact float64)."""

    __slots__ = ("count", "mean", "m2", "min_val", "max_val", "has_nan", "has_pos_inf", "has_neg_inf")

    def __init__(self):
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.min_val = float("inf")
        self.max_val = float("-inf")
        self.has_nan = False
        self.has_pos_inf = False
        self.has_neg_inf = False

    def add(self, x: float) -> None:
        v = float(x)
        self.count += 1
        if math.isnan(v):
            self.has_nan = True
            self.min_val = float("nan")
            self.max_val = float("nan")
            return
        if not self.has_nan:
            if v < self.min_val:
                self.min_val = v
            if v > self.max_val:
                self.max_val = v
        if math.isinf(v):
            if v > 0.0:
                self.has_pos_inf = True
            else:
                self.has_neg_inf = True
            return
        if not (self.has_nan or self.has_pos_inf or self.has_neg_inf):
            delta = v - self.mean
            self.mean += delta / self.count
            self.m2 += delta * (v - self.mean)

    def to_dict(self) -> Dict[str, float]:
        if self.count == 0:
            return {"mean": 0, "std": 0, "min": 0, "max": 0}
        if self.has_nan:
            return {"mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan")}
        if self.has_pos_inf or self.has_neg_inf:
            if self.has_pos_inf and self.has_neg_inf:
                mean_v = float("nan")
            elif self.has_pos_inf:
                mean_v = float("inf")
            else:
                mean_v = float("-inf")
            return {"mean": mean_v, "std": float("nan"), "min": self.min_val, "max": self.max_val}
        var = self.m2 / self.count
        return {
            "mean": self.mean,
            "std": math.sqrt(var) if var > 0.0 else 0.0,
            "min": self.min_val,
            "max": self.max_val,
        }


def can_use_c_thread_pool(
    *,
    planner_type: str | None,
    traffic_type: str | None,
    planner_cfg: dict[str, Any] | None = None,
    viz: bool = False,
    planner_viz: bool = False,
    compute_uncertainty: bool = False,
    episode_length: int = 91,
    goal_behavior: int = 3,
    reward_conditioning: bool = False,
    creward_deterministic: bool = False,
    env_reward_overrides: dict[str, Any] | None = None,
) -> bool:
    """Return True iff closed-loop Evaluator can run maps in the GIL-free in-process C thread pool.

    Shared by ``eval.py`` (for hardware RAM budgeting before creating ``EvaluatorConfig``)
    and ``Evaluator._can_use_c_thread_pool()`` so both agree 100% on in-process threaded
    (16 MiB/thread) vs multiprocess spawn (768 MiB/worker) budgeting.
    """
    overrides = env_reward_overrides or {}
    eff_goal_behavior = int(overrides.get("goal_behavior", goal_behavior))
    if eff_goal_behavior == 5:
        return False
    eff_rc = bool(overrides.get("reward_conditioning", reward_conditioning))
    eff_creward_det = bool(overrides.get("creward_deterministic", creward_deterministic))
    if eff_rc and not eff_creward_det:
        return False
    if viz or planner_viz or compute_uncertainty:
        return False
    resample_freq = int(overrides.get("resample_frequency", 910))
    if resample_freq > 0 and int(episode_length) >= resample_freq:
        return False
    if not (hasattr(binding, "vec_eval_episode_c_native") and hasattr(binding, "vec_eval_episode_pdm")):
        return False
    if planner_type not in ("idm", "constant_velocity", "pdm"):
        return False
    if traffic_type not in ("idm", "constant_velocity"):
        return False
    if planner_type == "pdm":
        p_sub = planner_cfg if isinstance(planner_cfg, dict) else {}
        proposal_other = str(p_sub.get("proposal_other", "constant_velocity"))
        if proposal_other not in ("constant_velocity", "idm"):
            return False
    return True


class Evaluator:
    """
    Evaluates planners across multiple maps sequentially.

    Args:
        config: Evaluator configuration
        ego_planner_factory: Factory function to create ego planner (agent 0)
        other_planner_factory: Factory function to create planner for other agents
    """

    def __init__(
        self,
        config: EvaluatorConfig,
        ego_planner_factory: EgoPlannerFactory,
        other_planner_factory: OtherPlannerFactory,
    ):
        self.config = config
        self.ego_planner_factory = ego_planner_factory
        self.other_planner_factory = other_planner_factory
        self.converter = ActionConverter(config.action_config)
        self.all_metrics: List[MapMetrics] = []
        self._total_maps = 0  # set in run()
        self._start_time = 0.0
        self._last_dashboard_render = 0.0
        self._console = Console()
        self._reset_dashboard_accumulators()
        self._hybrid_map_data: List[Dict[str, Any]] = []  # per-map hybrid diagnostics
        # Step-level uncertainty data (aggregated across all maps)
        self._step_aleatoric_all: List[float] = []
        self._step_epistemic_all: List[float] = []
        self._step_value_variance_all: List[float] = []
        self._step_rewards_all: List[float] = []
        self.resolved_num_workers: int = 1

    def _resolve_num_workers(self, map_ids: List[int]) -> int:
        """Resolve effective worker count for ``run()`` respecting manual override and safety."""
        from pufferlib.hardware import is_auto, recommend_eval_config, resolve_num_workers

        num_maps = len(map_ids)
        if num_maps <= 1:
            return 1

        can_c_threads = self._can_use_c_thread_pool()
        req = getattr(self.config, "num_workers", "auto")
        if not is_auto(req):
            target = resolve_num_workers(req, workload="drive_eval", in_process=can_c_threads)
        else:
            planner_type = None
            traffic_type = None
            planner_device = "auto"
            traffic_device = "auto"
            for factory in (self.ego_planner_factory, self.other_planner_factory):
                if isinstance(factory, functools.partial) and factory.args and isinstance(factory.args[0], dict):
                    cfg_dict = factory.args[0]
                    p_sec = cfg_dict.get("planner")
                    t_sec = cfg_dict.get("traffic")
                    if isinstance(p_sec, dict) and isinstance(t_sec, dict):
                        planner_type = p_sec.get("type", "pdm")
                        traffic_type = t_sec.get("type", "idm")
                        p_sub = p_sec.get(planner_type, {})
                        t_sub = t_sec.get(traffic_type, {})
                        if isinstance(p_sub, dict):
                            planner_device = p_sub.get("device", "auto")
                        if isinstance(t_sub, dict):
                            traffic_device = t_sub.get("device", "auto")
                        break
            if planner_type is not None and traffic_type is not None:
                plan = recommend_eval_config(
                    planner_type=planner_type,
                    traffic_type=traffic_type,
                    planner_device=planner_device,
                    traffic_device=traffic_device,
                    num_workers="auto",
                    num_maps=num_maps,
                    in_process=can_c_threads,
                    viz=(self.config.viz or self.config.planner_viz),
                    compute_uncertainty=self.config.compute_uncertainty,
                )
                target = plan.num_workers
            else:
                target = resolve_num_workers(
                    "auto",
                    workload="drive_eval",
                    num_items=num_maps,
                    in_process=can_c_threads,
                )

        pool_size = max(1, min(target, num_maps))
        if pool_size <= 1:
            return 1

        # Duplicate map_ids with viz enabled would contend on map_{map_id:03d}/ directories
        if (self.config.viz or self.config.planner_viz) and len(set(map_ids)) < num_maps:
            log.info("Duplicate map_ids with visualization enabled; falling back to num_workers=1")
            return 1

        # Verify factories and config can be pickled AND imported by spawn workers
        if not _is_factory_spawn_safe(self.ego_planner_factory) or not _is_factory_spawn_safe(
            self.other_planner_factory
        ):
            log.info("Planner factories are defined in __main__; using in-process execution")
            return 1
        try:
            pickle.dumps((self.config, self.ego_planner_factory, self.other_planner_factory))
        except (pickle.PicklingError, TypeError, AttributeError):
            log.info("Planner factories are not picklable; falling back to sequential num_workers=1")
            return 1

        return pool_size

    def _load_manifest(self) -> Dict[int, int]:
        """Load ego_agent_idx mapping from manifest.csv in the split directory.

        The manifest maps sequential map IDs (derived from new_filename like
        map_000042.bin -> 42) to ego_agent_idx values.
        """
        import csv as _csv
        import re as _re
        data_root = os.environ.get("DRIVE_BINARIES_DATA_ROOT", "")
        manifest_path = os.path.join(data_root, self.config.split, "manifest.csv")
        if not os.path.isfile(manifest_path):
            return {}
        mapping = {}
        with open(manifest_path, "r") as f:
            reader = _csv.DictReader(f)
            for row in reader:
                if "ego_agent_idx" not in row:
                    break  # manifest doesn't have ego_agent_idx column
                # Derive sequential map_id from new_filename (e.g., map_000042.bin -> 42)
                fname = row.get("new_filename", "")
                m = _re.search(r"map_(\d+)", fname)
                if m:
                    mid = int(m.group(1))
                else:
                    continue
                ego_idx = int(row["ego_agent_idx"])
                mapping[mid] = ego_idx
        if mapping:
            log.info("Loaded manifest with %d entries from %s", len(mapping), manifest_path)
        return mapping

    def _effective_resample_frequency(self) -> int:
        overrides = self.config.env_reward_overrides or {}
        return int(overrides.get("resample_frequency", 910))

    def _c_fast_path_safe_for_resample(self) -> bool:
        resample_freq = self._effective_resample_frequency()
        return resample_freq <= 0 or self.config.episode_length < resample_freq

    def _extract_pure_c_config(self) -> Optional[Dict[str, Any]]:
        """Detect known pure-C registry configs (IDM/CV/PDM vs IDM/CV) eligible for zero-Python-loop C eval."""
        if (
            self.config.viz
            or self.config.planner_viz
            or self.config.compute_uncertainty
            or not self._c_fast_path_safe_for_resample()
            or not hasattr(binding, "vec_eval_episode_c_native")
            or not hasattr(binding, "vec_eval_episode_pdm")
        ):
            return None

        ego_f = self.ego_planner_factory
        other_f = self.other_planner_factory
        if not (isinstance(ego_f, functools.partial) and isinstance(other_f, functools.partial)):
            return None
        if not (ego_f.args and isinstance(ego_f.args[0], dict) and other_f.args and isinstance(other_f.args[0], dict)):
            return None

        from pufferlib.planning.registry import create_ego_planner, create_traffic_controller

        if ego_f.func is not create_ego_planner or other_f.func is not create_traffic_controller:
            return None

        ego_cfg = ego_f.args[0]
        other_cfg = other_f.args[0]
        p_sec = ego_cfg.get("planner")
        t_sec = other_cfg.get("traffic")
        if not (isinstance(p_sec, dict) and isinstance(t_sec, dict)):
            return None

        planner_type = p_sec.get("type")
        traffic_type = t_sec.get("type")
        if planner_type not in ("idm", "constant_velocity", "pdm"):
            return None
        if traffic_type not in ("idm", "constant_velocity"):
            return None

        p_sub = p_sec.get(planner_type, {}) or {}
        t_sub = t_sec.get(traffic_type, {}) or {}

        if planner_type == "pdm":
            proposal_other = str(p_sub.get("proposal_other", "constant_velocity"))
            if proposal_other not in ("constant_velocity", "idm"):
                return None

        return {
            "planner_type": planner_type,
            "planner_cfg": p_sub,
            "traffic_type": traffic_type,
            "traffic_cfg": t_sub,
            "pdm_episode_length": int((ego_cfg.get("eval") or {}).get("episode_length", 91)),
        }

    def _can_use_c_thread_pool(self) -> bool:
        """Return True when maps can run concurrently in GIL-free C threads with 0 spawn overhead."""
        pure_c = self._extract_pure_c_config()
        if pure_c is None:
            return False
        return can_use_c_thread_pool(
            planner_type=pure_c["planner_type"],
            traffic_type=pure_c["traffic_type"],
            planner_cfg=pure_c["planner_cfg"],
            viz=self.config.viz,
            planner_viz=self.config.planner_viz,
            compute_uncertainty=self.config.compute_uncertainty,
            episode_length=self.config.episode_length,
            goal_behavior=self.config.goal_behavior,
            reward_conditioning=self.config.reward_conditioning,
            creward_deterministic=self.config.creward_deterministic,
            env_reward_overrides=self.config.env_reward_overrides,
        )

    def _finalize_c_episode_result(
        self,
        env: Drive,
        ego_agent_idx: int,
        actual_map_id: int,
        metrics: MapMetrics,
        component_names: tuple,
        component_totals: np.ndarray,
        component_totals_raw: np.ndarray,
        ep_res: tuple,
    ) -> List[Dict[str, Any]]:
        """Populate MapMetrics & collision_snapshots identically from C episode runner tuple."""
        (
            total_reward,
            num_steps,
            final_goal_distance,
            ego_speed_sum,
            ego_speed_steps,
            planning_time_ms,
            has_vec_log,
            col_payload,
        ) = ep_res
        env.tick += int(num_steps)
        metrics.total_reward = float(total_reward)
        metrics.num_steps = int(num_steps)
        metrics.final_goal_distance = float(final_goal_distance)
        metrics.planning_time_ms = float(planning_time_ms)

        at_fault_steps = 0
        collision_snapshots: List[Dict[str, Any]] = []
        if col_payload is not None and len(col_payload) == 9:
            col_step, other_idx, col_x, col_y, col_ox, col_oy, er, orr, hist_list = col_payload
            ego_col = {
                "x": float(col_x), "y": float(col_y),
                "vx": float(er[2]), "vy": float(er[3]),
                "heading": float(er[4]), "length": float(er[5]),
                "width": float(er[6]), "type": int(er[7]),
            }
            other_col = {
                "x": float(col_ox), "y": float(col_oy),
                "vx": float(orr[2]), "vy": float(orr[3]),
                "heading": float(orr[4]), "length": float(orr[5]),
                "width": float(orr[6]), "type": int(orr[7]),
            }
            ctype = classify_collision(ego_col, other_col)
            road_lanes = binding.vec_get_road_lanes(env.c_envs, 0)
            fault = is_at_fault(
                ctype, ego_col, other_col,
                entities=road_lanes,
                ego_position_history=hist_list,
            )
            if fault:
                at_fault_steps += 1
            log.debug(
                "  COLLISION step=%d type=%s fault=%s other_idx=%d",
                col_step, ctype, fault, other_idx,
            )
            _keys = ["x", "y", "vx", "vy", "heading", "length", "width"]
            collision_snapshots.append({
                "map_id": actual_map_id,
                "step": int(col_step),
                "ego": {k: ego_col.get(k, 0) for k in _keys},
                "other": {k: other_col.get(k, 0) for k in _keys},
                "collision_type": ctype.name if hasattr(ctype, "name") else str(ctype),
                "at_fault": fault,
                "ego_position_history": hist_list,
            })

        infos = []
        if has_vec_log:
            lg = binding.vec_log(env.c_envs, env.num_agents)
            if lg:
                infos.append(lg)

        ego_info = None
        if infos:
            ego_info = infos[ego_agent_idx] if len(infos) > ego_agent_idx else infos
        elif hasattr(env, "get_agent_log"):
            ego_info = env.get_agent_log(ego_agent_idx)
        elif hasattr(env, "get_episode_log"):
            ego_info = env.get_episode_log()

        if isinstance(ego_info, dict) and ego_info:
            completion_rate = ego_info.get("completion_rate", -1)
            metrics.goal_reached = completion_rate > 0 if completion_rate != -1 else False
            metrics.collision_rate = ego_info.get("collision_rate", -1)
            metrics.offroad_rate = ego_info.get("offroad_rate", -1)
            metrics.episode_return = ego_info.get("episode_return", -1)
            metrics.score = ego_info.get("score", -1)
            metrics.lane_alignment_rate = ego_info.get("lane_alignment_rate", -1)
            steps_alive = max(ego_info.get("lane_distance_count", 0.0), 1.0)
            viol = ego_info.get("comfort_violations", 0.0)
            aligned = ego_info.get("lane_aligned_steps", 0.0)
            mean_dist = ego_info.get("lane_distance_avg", 0.0)
            metrics.score_comfort = max(0.0, 1.0 - min(viol / (3.0 * steps_alive), 1.0))
            metrics.score_l_align = max(0.0, min(aligned / steps_alive, 1.0))
            metrics.score_l_center = max(0.0, 1.0 - min(mean_dist / 2.0, 1.0))

        metrics.at_fault_collision_rate = 1.0 if at_fault_steps > 0 else 0.0
        metrics.mean_speed_mps = float(ego_speed_sum) / max(int(ego_speed_steps), 1)
        return collision_snapshots

    def _can_use_pure_c_batch(self) -> bool:
        """Return True when env_reward_overrides are fully supported by binding.eval_maps_batch."""
        overrides = self.config.env_reward_overrides or {}
        if overrides.get("mix_traffic"):
            return False
        if overrides.get("placeholder_agents", 0):
            return False
        if overrides.get("idm_others"):
            return False
        if "control_mode" in overrides or "init_mode" in overrides:
            return False
        return True

    def _run_pure_c_batch(
        self,
        map_ids: List[int],
        ego_agent_indices: Dict[int, int],
        pool_size: int,
        all_collision_snapshots: List[Dict[str, Any]],
    ) -> None:
        """Run all maps in one GIL-free C batch (1..pool_size C threads, zero obs buffers)."""
        pure_c_cfg = self._extract_pure_c_config()
        assert pure_c_cfg is not None
        for mid in map_ids:
            if mid < 0:
                raise ValueError(f"map_id must be non-negative, got {mid}")

        overrides = dict(self.config.env_reward_overrides or {})
        data_root = overrides.get("data_root") or os.environ.get("DRIVE_BINARIES_DATA_ROOT")
        if not data_root:
            raise ValueError(
                "data_root is not specified and environment variable DRIVE_BINARIES_DATA_ROOT is not set"
            )
        split = str(overrides.get("split", self.config.split))
        eval_ini = str(
            overrides.get("ini_file")
            or os.path.join(os.path.dirname(__file__), "..", "config", "evaluation.ini")
        )
        action_type = str(overrides.get("action_type", self.config.action_type))
        dynamics_model = str(overrides.get("dynamics_model", self.config.dynamics_model))
        action_type_flag = 0 if action_type == "discrete" else 1
        dynamics_flag = 1 if dynamics_model == "jerk" else 0
        report_interval = int(overrides.get("report_interval", 1))
        should_end_on_done = 1 if self.config.goal_behavior >= 2 else 0

        c_kwargs: Dict[str, Any] = {
            "data_root": data_root,
            "split": split,
            "ini_file": eval_ini,
            "human_agent_idx": 0,
            "episode_length": int(overrides.get("episode_length", self.config.episode_length)),
            "action_type_override": action_type_flag,
            "dynamics_model_override": dynamics_flag,
            "reward_conditioning": int(bool(overrides.get("reward_conditioning", self.config.reward_conditioning))),
            "creward_deterministic": int(bool(overrides.get("creward_deterministic", self.config.creward_deterministic))),
            "max_controlled_agents": int(overrides.get("max_controlled_agents", -1)),
            "idm_others": 0,
            "init_mode": 0,
            "control_mode": 4,
            "init_steps": int(overrides.get("init_steps", 0)),
            "goal_behavior": int(overrides.get("goal_behavior", self.config.goal_behavior)),
            "goal_target_distance": float(overrides.get("goal_target_distance", self.config.goal_target_distance)),
            "goal_lane_change_prob": float(overrides.get("goal_lane_change_prob", self.config.goal_lane_change_prob)),
            "goal_radius": float(overrides.get("goal_radius", 2.0)),
            "goal_speed": float(overrides.get("goal_speed", 100.0)),
            "collision_behavior": int(overrides.get("collision_behavior", self.config.collision_behavior)),
            "offroad_behavior": int(overrides.get("offroad_behavior", self.config.offroad_behavior)),
            "termination_mode": int(overrides.get("termination_mode", self.config.termination_mode)),
            "include_global_state": int(bool(overrides.get("include_global_state", False))),
            "placeholder_agents": 0,
            "max_obs_partners": int(overrides.get("max_obs_partners", binding.MAX_OBS_PARTNERS)),
        }
        if getattr(self.config, "emit_jerk_ego_obs", False) or overrides.get("emit_jerk_ego_obs"):
            c_kwargs["emit_jerk_ego_obs"] = 1
        for rk, default_val in (
            ("reward_speed_limit", -0.1),
            ("reward_lane_alignment", 0.0),
            ("reward_lane_distance", 0.0),
            ("reward_velocity", 0.0),
            ("reward_comfort", 0.0),
            ("reward_l_align", 0.0),
            ("reward_l_align_vel", 0.5),
            ("reward_l_center", 0.0),
            ("reward_l_center_bias", 0.0),
            ("reward_reverse", 0.0),
            ("reward_jerk_legacy", 0.0),
            ("reward_timestep", 0.0),
        ):
            val = overrides.get(rk, default_val)
            if val is not None:
                c_kwargs[rk] = float(val)

        if c_kwargs["creward_deterministic"]:
            creward_ego = dict(overrides.get("creward_ego", self.config.creward_ego) or {})
            creward_traffic = Drive._normalize_creward_traffic(
                overrides.get("creward_traffic", self.config.creward_traffic)
            )
            for field in Drive._CREWARD_FIELDS:
                c_kwargs[f"creward_ego_{field}"] = float(creward_ego.get(field, 0.0))
            profiles = creward_traffic or [{}]
            c_kwargs["creward_traffic_count"] = len(profiles)
            for pi, prof in enumerate(profiles):
                for field in Drive._CREWARD_FIELDS:
                    c_kwargs[f"creward_traffic_{pi}_{field}"] = float(prof.get(field, 0.0))

        MOVEMENT_DYNAMICS = 0
        MOVEMENT_IDM = 1
        planner_type = pure_c_cfg["planner_type"]
        p_sub = pure_c_cfg["planner_cfg"]
        traffic_type = pure_c_cfg["traffic_type"]
        t_sub = pure_c_cfg["traffic_cfg"]

        traffic_mode = MOVEMENT_IDM if traffic_type == "idm" else MOVEMENT_DYNAMICS
        t_tv = float(t_sub.get("target_velocity", 15.0))
        t_mg = float(t_sub.get("min_gap", 1.0))
        t_ht = float(t_sub.get("headway_time", 1.5))
        t_am = float(t_sub.get("accel_max", 1.0))
        t_dm = float(t_sub.get("decel_max", 2.0))

        pdm_vels = None
        pdm_offs = None
        pdm_other_mode = MOVEMENT_DYNAMICS
        pdm_horizon = 0
        pdm_target_speed_norm = 0.0
        pdm_ep_len = int(self.config.episode_length)

        if planner_type == "pdm":
            from pufferlib.planning.registry import _build_pdm_config

            planner_mode = 2
            pdm_ep_len_cfg = int(pure_c_cfg.get("pdm_episode_length", 91))
            pdm_cfg = _build_pdm_config(p_sub, pdm_ep_len_cfg)
            max_vel_ms = pdm_cfg.max_velocity if pdm_cfg.max_velocity > 0 else pdm_cfg.max_velocity_kmh / 3.6
            pdm_vels = np.array(
                [frac * max_vel_ms for frac in pdm_cfg.velocity_fractions for _ in pdm_cfg.lateral_offsets],
                dtype=np.float32,
            )
            pdm_offs = np.array(
                [off for _ in pdm_cfg.velocity_fractions for off in pdm_cfg.lateral_offsets],
                dtype=np.float32,
            )
            p_tv = float(max_vel_ms)
            p_mg = float(pdm_cfg.idm_min_gap)
            p_ht = float(pdm_cfg.idm_headway_time)
            p_am = float(pdm_cfg.idm_accel_max)
            p_dm = float(pdm_cfg.idm_decel_max)
            pdm_other_mode = MOVEMENT_IDM if pdm_cfg.proposal_other_planner == "idm" else MOVEMENT_DYNAMICS
            pdm_horizon = int(pdm_cfg.horizon)
            pdm_target_speed_norm = float((pdm_cfg.target_speed_kmh / 3.6) / 100.0)
            pdm_ep_len = int(pdm_cfg.episode_length)
        elif planner_type == "idm":
            planner_mode = 1
            p_tv = float(p_sub.get("target_velocity", 15.0))
            p_mg = float(p_sub.get("min_gap", 1.0))
            p_ht = float(p_sub.get("headway_time", 1.5))
            p_am = float(p_sub.get("accel_max", 1.0))
            p_dm = float(p_sub.get("decel_max", 2.0))
        else:
            planner_mode = 0
            p_tv, p_mg, p_ht, p_am, p_dm = 15.0, 1.0, 1.5, 1.0, 2.0

        ego_reqs = [int(ego_agent_indices.get(mid, 0)) for mid in map_ids]
        if pool_size > 1:
            log.info(
                "Running Evaluator across %d GIL-free C threads (%d maps, zero-obs C batch)",
                pool_size,
                len(map_ids),
            )
        # Run large batches in a single GIL-free C call so full-batch LPT scheduling
        # eliminates inter-chunk straggler barriers while keeping huge runs interruptible.
        chunk_size = max(int(pool_size) * 64, 64)
        component_names = Drive.REWARD_COMPONENT_NAMES
        _keys = ["x", "y", "vx", "vy", "heading", "length", "width"]
        for chunk_start in range(0, len(map_ids), chunk_size):
            chunk_end = min(chunk_start + chunk_size, len(map_ids))
            chunk_map_ids = map_ids[chunk_start:chunk_end]
            chunk_ego_reqs = ego_reqs[chunk_start:chunk_end]
            raw_results = binding.eval_maps_batch(
                chunk_map_ids,
                chunk_ego_reqs,
                int(pool_size),
                planner_mode,
                p_tv,
                p_mg,
                p_ht,
                p_am,
                p_dm,
                traffic_mode,
                t_tv,
                t_mg,
                t_ht,
                t_am,
                t_dm,
                int(self.config.episode_length),
                should_end_on_done,
                report_interval,
                pdm_vels,
                pdm_offs,
                pdm_other_mode,
                pdm_horizon,
                pdm_target_speed_norm,
                pdm_ep_len,
                **c_kwargs,
            )

            for local_idx, item in enumerate(raw_results):
                map_idx = chunk_start + local_idx
                if item is None:
                    log.warning("  Skipped map %d (ID=%d)", map_idx, map_ids[map_idx])
                    continue
                (
                    actual_map_id,
                    _ego_action_idx,
                    map_time_s,
                    ep_res,
                    comp_totals,
                    comp_totals_raw,
                    log_tuple,
                    road_lanes,
                ) = item
                (
                    total_reward,
                    num_steps,
                    final_goal_distance,
                    ego_speed_sum,
                    ego_speed_steps,
                    planning_time_ms,
                    _has_vec_log,
                    col_payload,
                ) = ep_res

                metrics = MapMetrics(map_id=int(actual_map_id))
                metrics.total_reward = float(total_reward)
                metrics.num_steps = int(num_steps)
                metrics.final_goal_distance = float(final_goal_distance)
                metrics.planning_time_ms = float(planning_time_ms)
                metrics.total_time_s = float(map_time_s)

                at_fault_steps = 0
                if col_payload is not None and len(col_payload) == 9:
                    col_step, other_idx, col_x, col_y, col_ox, col_oy, er, orr, hist_list = col_payload
                    ego_col = {
                        "x": float(col_x), "y": float(col_y),
                        "vx": float(er[2]), "vy": float(er[3]),
                        "heading": float(er[4]), "length": float(er[5]),
                        "width": float(er[6]), "type": int(er[7]),
                    }
                    other_col = {
                        "x": float(col_ox), "y": float(col_oy),
                        "vx": float(orr[2]), "vy": float(orr[3]),
                        "heading": float(orr[4]), "length": float(orr[5]),
                        "width": float(orr[6]), "type": int(orr[7]),
                    }
                    ctype = classify_collision(ego_col, other_col)
                    fault = is_at_fault(
                        ctype, ego_col, other_col,
                        entities=road_lanes if road_lanes is not None else [],
                        ego_position_history=hist_list,
                    )
                    if fault:
                        at_fault_steps += 1
                    all_collision_snapshots.append({
                        "map_id": int(actual_map_id),
                        "step": int(col_step),
                        "ego": {k: ego_col.get(k, 0) for k in _keys},
                        "other": {k: other_col.get(k, 0) for k in _keys},
                        "collision_type": ctype.name if hasattr(ctype, "name") else str(ctype),
                        "at_fault": fault,
                        "ego_position_history": hist_list,
                    })

                if log_tuple is not None:
                    (
                        completion_rate,
                        collision_rate,
                        offroad_rate,
                        episode_return,
                        score,
                        lane_alignment_rate,
                        lane_distance_count,
                        comfort_violations,
                        lane_aligned_steps,
                        lane_distance_avg,
                    ) = log_tuple
                    metrics.goal_reached = completion_rate > 0 if completion_rate != -1 else False
                    metrics.collision_rate = float(collision_rate)
                    metrics.offroad_rate = float(offroad_rate)
                    metrics.episode_return = float(episode_return)
                    metrics.score = float(score)
                    metrics.lane_alignment_rate = float(lane_alignment_rate)
                    steps_alive = max(float(lane_distance_count), 1.0)
                    metrics.score_comfort = max(0.0, 1.0 - min(float(comfort_violations) / (3.0 * steps_alive), 1.0))
                    metrics.score_l_align = max(0.0, min(float(lane_aligned_steps) / steps_alive, 1.0))
                    metrics.score_l_center = max(0.0, 1.0 - min(float(lane_distance_avg) / 2.0, 1.0))

                metrics.at_fault_collision_rate = 1.0 if at_fault_steps > 0 else 0.0
                metrics.mean_speed_mps = float(ego_speed_sum) / max(int(ego_speed_steps), 1)
                metrics.reward_components = {
                    name: float(comp_totals[i]) for i, name in enumerate(component_names)
                }
                metrics.reward_components_raw = {
                    name: float(comp_totals_raw[i]) for i, name in enumerate(component_names)
                }
                self.all_metrics.append(metrics)

        self._print_dashboard(force=True)

    def _build_metrics_from_c_batch_item(
        self,
        item: tuple,
        component_names: tuple,
        all_collision_snapshots: List[Dict[str, Any]],
        extra_planning_time_ms: float = 0.0,
    ) -> MapMetrics:
        """Convert one C eval batch result tuple into MapMetrics & collision snapshots."""
        (
            actual_map_id,
            _ego_action_idx,
            map_time_s,
            ep_res,
            comp_totals,
            comp_totals_raw,
            log_tuple,
            road_lanes,
        ) = item
        (
            total_reward,
            num_steps,
            final_goal_distance,
            ego_speed_sum,
            ego_speed_steps,
            planning_time_ms,
            _has_vec_log,
            col_payload,
        ) = ep_res

        metrics = MapMetrics(map_id=int(actual_map_id))
        metrics.total_reward = float(total_reward)
        metrics.num_steps = int(num_steps)
        metrics.final_goal_distance = float(final_goal_distance)
        metrics.planning_time_ms = float(planning_time_ms) + float(extra_planning_time_ms)
        metrics.total_time_s = float(map_time_s)

        at_fault_steps = 0
        _keys = ["x", "y", "vx", "vy", "heading", "length", "width"]
        if col_payload is not None and len(col_payload) == 9:
            col_step, _other_idx, col_x, col_y, col_ox, col_oy, er, orr, hist_list = col_payload
            ego_col = {
                "x": float(col_x), "y": float(col_y),
                "vx": float(er[2]), "vy": float(er[3]),
                "heading": float(er[4]), "length": float(er[5]),
                "width": float(er[6]), "type": int(er[7]),
            }
            other_col = {
                "x": float(col_ox), "y": float(col_oy),
                "vx": float(orr[2]), "vy": float(orr[3]),
                "heading": float(orr[4]), "length": float(orr[5]),
                "width": float(orr[6]), "type": int(orr[7]),
            }
            ctype = classify_collision(ego_col, other_col)
            fault = is_at_fault(
                ctype, ego_col, other_col,
                entities=road_lanes if road_lanes is not None else [],
                ego_position_history=hist_list,
            )
            if fault:
                at_fault_steps += 1
            all_collision_snapshots.append({
                "map_id": int(actual_map_id),
                "step": int(col_step),
                "ego": {k: ego_col.get(k, 0) for k in _keys},
                "other": {k: other_col.get(k, 0) for k in _keys},
                "collision_type": ctype.name if hasattr(ctype, "name") else str(ctype),
                "at_fault": fault,
                "ego_position_history": hist_list,
            })

        if log_tuple is not None:
            (
                completion_rate,
                collision_rate,
                offroad_rate,
                episode_return,
                score,
                lane_alignment_rate,
                lane_distance_count,
                comfort_violations,
                lane_aligned_steps,
                lane_distance_avg,
            ) = log_tuple
            metrics.goal_reached = completion_rate > 0 if completion_rate != -1 else False
            metrics.collision_rate = float(collision_rate)
            metrics.offroad_rate = float(offroad_rate)
            metrics.episode_return = float(episode_return)
            metrics.score = float(score)
            metrics.lane_alignment_rate = float(lane_alignment_rate)
            steps_alive = max(float(lane_distance_count), 1.0)
            metrics.score_comfort = max(0.0, 1.0 - min(float(comfort_violations) / (3.0 * steps_alive), 1.0))
            metrics.score_l_align = max(0.0, min(float(lane_aligned_steps) / steps_alive, 1.0))
            metrics.score_l_center = max(0.0, 1.0 - min(float(lane_distance_avg) / 2.0, 1.0))

        metrics.at_fault_collision_rate = 1.0 if at_fault_steps > 0 else 0.0
        metrics.mean_speed_mps = float(ego_speed_sum) / max(int(ego_speed_steps), 1)
        metrics.reward_components = {
            name: float(comp_totals[i]) for i, name in enumerate(component_names)
        }
        metrics.reward_components_raw = {
            name: float(comp_totals_raw[i]) for i, name in enumerate(component_names)
        }
        return metrics

    def _can_use_wavefront_eval(self, map_ids: List[int]) -> bool:
        """Return True when multi-map C-parallel wavefront batching is bit-exact and safe."""
        if len(map_ids) < 2:
            return False
        if self.config.batch_size == 1:
            return False
        if self.config.viz or self.config.planner_viz or self.config.compute_uncertainty:
            return False
        if not self._c_fast_path_safe_for_resample():
            return False
        if not hasattr(binding, "vec_eval_batch_create"):
            return False
        overrides = self.config.env_reward_overrides or {}
        eff_gb = int(overrides.get("goal_behavior", self.config.goal_behavior))
        eff_rc = bool(overrides.get("reward_conditioning", self.config.reward_conditioning))
        eff_cd = bool(overrides.get("creward_deterministic", self.config.creward_deterministic))
        if eff_gb == 5:
            return False
        if eff_rc and not eff_cd:
            return False
        if overrides.get("mix_traffic") or overrides.get("idm_random_velocity"):
            return False
        return True

    def _resolve_wavefront_params(
        self,
        num_maps: int,
        *,
        batch_size_override: Any = None,
        c_workers_override: Any = None,
        skip_observations: bool = False,
    ) -> tuple[int, int]:
        """Resolve hardware-adaptive (batch_size, c_sim_workers) for wavefront eval."""
        from pufferlib.hardware import (
            is_auto,
            probe_hardware,
            resolve_eval_batch_size,
            resolve_num_workers,
        )

        req_bs = self.config.batch_size if batch_size_override is None else batch_size_override
        req_w = self.config.num_workers if c_workers_override is None else c_workers_override
        hw = getattr(self, "_cached_hw_profile", None)
        if hw is None and (is_auto(req_bs) or is_auto(req_w)):
            hw = probe_hardware()
            self._cached_hw_profile = hw

        eff_bs = resolve_eval_batch_size(
            req_bs,
            num_maps=num_maps,
            skip_observations=skip_observations,
            hw=hw,
        )

        if not is_auto(req_w):
            eff_w = resolve_num_workers(
                req_w, workload="drive_eval", num_items=eff_bs, hw=hw, in_process=True
            )
        else:
            if mp.current_process().name == "MainProcess":
                eff_w = resolve_num_workers(
                    "auto", workload="drive_eval", num_items=eff_bs, hw=hw, in_process=True
                )
            else:
                per_proc = max(1, hw.effective_physical_cores // max(1, hw.gpu_count))
                eff_w = max(1, min(8, per_proc, eff_bs))
        return eff_bs, eff_w

    def _build_wavefront_drive_kwargs(
        self,
        chunk_map_ids: List[int],
        chunk_ego_reqs: List[int],
        c_workers: int,
        skip_observations: bool,
    ) -> Dict[str, Any]:
        """Build Drive(**kwargs) for a wavefront chunk matching _create_env() bit-for-bit."""
        eval_ini = os.path.join(os.path.dirname(__file__), "..", "config", "evaluation.ini")
        env_kwargs: Dict[str, Any] = dict(
            use_all_maps=False,
            resample_frequency=910,
            episode_length=self.config.episode_length,
            action_type=self.config.action_type,
            dynamics_model=self.config.dynamics_model,
            reward_conditioning=self.config.reward_conditioning,
            creward_deterministic=self.config.creward_deterministic,
            ego_entity_idx=-1,
            ego_entity_indices=chunk_ego_reqs,
            creward_ego=self.config.creward_ego,
            creward_traffic=self.config.creward_traffic,
            max_controlled_agents=-1,
            goal_behavior=self.config.goal_behavior,
            goal_lane_change_prob=self.config.goal_lane_change_prob,
            goal_target_distance=self.config.goal_target_distance,
            collision_behavior=self.config.collision_behavior,
            offroad_behavior=self.config.offroad_behavior,
            termination_mode=self.config.termination_mode,
            map_ids=chunk_map_ids,
            split=self.config.split,
            goal_speed=100,
            goal_radius=2.0,
            human_agent_idx=0,
            control_mode="control_evaluation",
            num_agents=128,
            ini_file=eval_ini,
            num_workers=c_workers,
            skip_observations=skip_observations,
        )
        for k, v in (self.config.env_reward_overrides or {}).items():
            if k in ("num_maps", "map_id", "map_ids", "use_all_maps", "num_workers", "skip_observations"):
                continue
            env_kwargs[k] = v
        if getattr(self.config, "emit_jerk_ego_obs", False):
            env_kwargs["emit_jerk_ego_obs"] = True
        return env_kwargs

    def _extract_c_native_traffic_cfg(self) -> Optional[tuple[str, Dict[str, Any]]]:
        """Return (traffic_type, sub_cfg) if other_planner_factory is standard registry IDM/CV."""
        other_f = self.other_planner_factory
        if not isinstance(other_f, functools.partial):
            return None
        if not (other_f.args and isinstance(other_f.args[0], dict)):
            return None
        from pufferlib.planning.registry import create_traffic_controller

        if other_f.func is not create_traffic_controller:
            return None
        t_sec = other_f.args[0].get("traffic")
        if not isinstance(t_sec, dict):
            return None
        t_type = t_sec.get("type")
        if t_type in ("idm", "constant_velocity", "expert"):
            return t_type, (t_sec.get(t_type, {}) or {})
        return None

    def _discrete_neutral_index(self) -> int:
        """Return neutral discrete action index for current dynamics model."""
        if self.config.dynamics_model == "jerk":
            # JERK_LONG=[-15, -4, 0, 4] (idx 2 = 0), JERK_LAT=[-4, 0, 4] (idx 1 = 0)
            return 2 * 3 + 1
        return self.converter.neutral_index

    @staticmethod
    def _safe_close_planner(planner: Any) -> None:
        if planner is None:
            return
        try:
            if hasattr(planner, "close") and callable(planner.close):
                planner.close()
            elif hasattr(planner, "batch_env"):
                planner.batch_env.close()
        except Exception:
            log.exception("Error closing planner %r", type(planner).__name__)

    def _run_custom_wavefront_batch(
        self,
        map_ids: List[int],
        ego_agent_indices: Dict[int, int],
        all_collision_snapshots: List[Dict[str, Any]],
    ) -> None:
        """Evaluate custom/external single-agent planners across synchronized multi-map C wavefronts.

        Preserves exact 1-map semantics via ``_SubDriveView`` while parallelizing map
        loading, resets, IDM/Expert traffic setup, observation computation, and stepping
        across C worker threads with zero per-map ``gc.collect()`` or CUDA cache flushes.
        """
        for mid in map_ids:
            if mid < 0:
                raise ValueError(f"map_id must be non-negative, got {mid}")

        ego_reqs = [int(ego_agent_indices.get(mid, 0)) for mid in map_ids]
        c_native_traffic = self._extract_c_native_traffic_cfg()
        known_skip_obs = (
            getattr(self.ego_planner_factory, "requires_observations", True) is False
            and c_native_traffic is not None
        )
        batch_size, c_workers = self._resolve_wavefront_params(
            len(map_ids), skip_observations=known_skip_obs
        )
        should_end_on_done = 1 if self.config.goal_behavior >= 2 else 0
        is_discrete = self.config.action_type == "discrete"
        neutral_disc_idx = self._discrete_neutral_index() if is_discrete else 0
        component_names = Drive.REWARD_COMPONENT_NAMES

        log.info(
            "Running wavefront Evaluator (batch_size=%d, c_workers=%d, %d maps)",
            batch_size,
            c_workers,
            len(map_ids),
        )

        idx = 0
        total_n = len(map_ids)
        while idx < total_n:
            chunk_end = min(idx + batch_size, total_n)
            chunk_map_ids = map_ids[idx:chunk_end]
            chunk_ego_reqs = ego_reqs[idx:chunk_end]

            env_kwargs = self._build_wavefront_drive_kwargs(
                chunk_map_ids, chunk_ego_reqs, c_workers, skip_observations=known_skip_obs
            )
            try:
                batch_env = Drive(**env_kwargs)
            except ValueError as exc:
                if "No active agents found" in str(exc):
                    for k in range(idx, chunk_end):
                        log.warning("  Skipped map %d (ID=%d)", k, map_ids[k])
                    idx = chunk_end
                    continue
                raise

            B = batch_env.num_envs
            loaded_slots = batch_env.loaded_map_slots
            sub_views: List[_SubDriveView] = []
            other_planners: List[Any] = [None] * B
            ego_planners: List[Any] = [None] * B
            fallback_to_single = False
            retry_with_obs = False

            try:
                if is_discrete:
                    batch_env.actions.fill(neutral_disc_idx)
                binding.vec_set_skip_observations(batch_env.c_envs, 1)
                batch_env.reset()

                sub_handles, sub_cap = binding.vec_create_subview_handles(batch_env.c_envs)
                ego_action_indices = np.full((B,), -1, dtype=np.int32)
                valid_slots: List[int] = []

                for i in range(B):
                    orig_local = loaded_slots[i]
                    req_ego = chunk_ego_reqs[orig_local]
                    sv = _SubDriveView(batch_env, sub_handles[i], sub_cap, i, human_agent_idx=req_ego)
                    sub_views.append(sv)
                    if req_ego == 0:
                        ego_action_indices[i] = 0
                        valid_slots.append(i)
                    else:
                        active_idx = binding.vec_get_active_agent_indices(sv.c_envs, 0)
                        try:
                            pos = list(active_idx).index(req_ego)
                        except ValueError:
                            log.warning(
                                "Ego entity %d not in active agents for map %d, skipping",
                                req_ego,
                                chunk_map_ids[orig_local],
                            )
                            continue
                        ego_action_indices[i] = pos
                        valid_slots.append(i)

                if not valid_slots:
                    for k in range(idx, chunk_end):
                        log.warning("  Skipped map %d (ID=%d)", k, map_ids[k])
                    idx = chunk_end
                    continue

                new_batch_cap = batch_size
                observed_other_planner = c_native_traffic is not None
                if c_native_traffic is not None:
                    t_type, t_sub = c_native_traffic
                    if t_type == "idm":
                        binding.vec_configure_idm_traffic_batch(
                            batch_env.c_envs,
                            ego_action_indices,
                            float(t_sub.get("target_velocity", 15.0)),
                            float(t_sub.get("min_gap", 1.0)),
                            float(t_sub.get("headway_time", 1.5)),
                            float(t_sub.get("accel_max", 1.0)),
                            float(t_sub.get("decel_max", 2.0)),
                        )
                    elif t_type == "expert":
                        binding.vec_configure_expert_traffic_batch(
                            batch_env.c_envs, ego_action_indices
                        )
                    other_is_c_native = True
                else:
                    other_is_c_native = True
                    first_op = None
                    kept_slots: List[int] = []
                    for i in valid_slots:
                        sv = sub_views[i]
                        if sv.num_agents > 1:
                            orig_local = loaded_slots[i]
                            try:
                                op = self.other_planner_factory(
                                    sv, self.config.action_config, int(ego_action_indices[i])
                                )
                            except Exception:
                                log.exception(
                                    "Error evaluating map %d (ID %d)",
                                    idx + orig_local,
                                    chunk_map_ids[orig_local],
                                )
                                ego_action_indices[i] = -1
                                continue
                            other_planners[i] = op
                            observed_other_planner = True
                            if getattr(type(op), "plan", None) not in _C_NATIVE_TRAFFIC_PLANS:
                                other_is_c_native = False
                            if first_op is None:
                                first_op = op
                            elif len(valid_slots) > 2:
                                u_bytes, u_cuda = _detect_unshared_torch_module_info(first_op, op)
                                if u_bytes > 0 and (u_cuda or u_bytes > 32 * 1024 * 1024):
                                    fallback_to_single = True
                                    break
                                if u_bytes > 0:
                                    new_batch_cap = max(
                                        1, min(new_batch_cap, (256 * 1024 * 1024) // u_bytes)
                                    )
                                    if new_batch_cap < len(valid_slots):
                                        fallback_to_single = True
                                        break
                        kept_slots.append(i)
                    if not fallback_to_single:
                        valid_slots = kept_slots

                if not fallback_to_single and not valid_slots:
                    for k in range(idx, chunk_end):
                        log.warning("  Skipped map %d (ID=%d)", k, map_ids[k])
                    idx = chunk_end
                    continue

                if not fallback_to_single:
                    if batch_env.observations.size == 0 and not other_is_c_native:
                        known_skip_obs = False
                        retry_with_obs = True
                    elif batch_env.observations.size > 0 and not known_skip_obs:
                        if other_is_c_native:
                            binding.vec_set_obs_ego_only_per_env(batch_env.c_envs, ego_action_indices)
                        else:
                            binding.vec_set_obs_ego_only(batch_env.c_envs, -1)
                        binding.vec_set_skip_observations(batch_env.c_envs, 0)
                        binding.vec_compute_observations(batch_env.c_envs)

                if not fallback_to_single and not retry_with_obs:
                    first_ep = None
                    kept_slots = []
                    for i in valid_slots:
                        sv = sub_views[i]
                        orig_local = loaded_slots[i]
                        try:
                            ep = self.ego_planner_factory(
                                sv, self.config.action_config, other_planners[i], int(ego_action_indices[i])
                            )
                        except Exception:
                            log.exception(
                                "Error evaluating map %d (ID %d)",
                                idx + orig_local,
                                chunk_map_ids[orig_local],
                            )
                            self._safe_close_planner(other_planners[i])
                            other_planners[i] = None
                            ego_action_indices[i] = -1
                            continue
                        ego_planners[i] = ep
                        if (
                            hasattr(ep, "last_counterfactual_action")
                            or hasattr(ep, "_step_planners")
                            or isinstance(ep, PDMPlanner)
                        ):
                            fallback_to_single = True
                            break
                        if first_ep is None:
                            first_ep = ep
                        elif len(valid_slots) > 2:
                            u_bytes, u_cuda = _detect_unshared_torch_module_info(first_ep, ep)
                            if u_bytes > 0 and (u_cuda or u_bytes > 32 * 1024 * 1024):
                                fallback_to_single = True
                                break
                            if u_bytes > 0:
                                new_batch_cap = max(
                                    1, min(new_batch_cap, (256 * 1024 * 1024) // u_bytes)
                                )
                                if new_batch_cap < len(valid_slots):
                                    fallback_to_single = True
                                    break
                        kept_slots.append(i)
                    if not fallback_to_single:
                        valid_slots = kept_slots

                if retry_with_obs:
                    continue

                if fallback_to_single:
                    for i in range(B):
                        self._safe_close_planner(ego_planners[i])
                        ego_planners[i] = None
                        self._safe_close_planner(other_planners[i])
                        other_planners[i] = None
                    batch_env.close()
                    if new_batch_cap < batch_size and new_batch_cap > 1:
                        batch_size = new_batch_cap
                        continue
                    for k in range(idx, chunk_end):
                        ego_idx_req = ego_reqs[k]
                        metrics, snaps = self._evaluate_map(k, map_ids[k], ego_agent_idx=ego_idx_req)
                        all_collision_snapshots.extend(snaps)
                        if metrics is not None:
                            self.all_metrics.append(metrics)
                        else:
                            log.warning("  Skipped map %d (ID=%d)", k, map_ids[k])
                    self._print_dashboard(force=(chunk_end == total_n))
                    idx = chunk_end
                    continue

                if not valid_slots:
                    for k in range(idx, chunk_end):
                        log.warning("  Skipped map %d (ID=%d)", k, map_ids[k])
                    idx = chunk_end
                    continue

                ego_needs_obs = any(
                    bool(getattr(ego_planners[i], "requires_observations", True)) for i in valid_slots
                )

                # Use zero-copy slice(1, None) / slice(0, -1) when ego is at index 0 or N-1
                # instead of boolean mask indexing (avoids ~65 GB of obs copies across 2,000 maps).
                other_selectors: List[Any] = [None] * B
                other_needs_obs = False
                if not other_is_c_native:
                    for i in valid_slots:
                        op_i = other_planners[i]
                        n_ag = sub_views[i].num_agents
                        if op_i is not None and n_ag > 1:
                            if getattr(type(op_i), "plan", None) not in _C_NATIVE_TRAFFIC_PLANS:
                                ea = int(ego_action_indices[i])
                                if ea == 0:
                                    other_selectors[i] = slice(1, None)
                                elif ea == n_ag - 1:
                                    other_selectors[i] = slice(0, -1)
                                else:
                                    m = np.ones(n_ag, dtype=bool)
                                    m[ea] = False
                                    other_selectors[i] = m
                                if bool(getattr(op_i, "requires_observations", True)):
                                    other_needs_obs = True

                if batch_env.observations.size == 0 and (ego_needs_obs or other_needs_obs):
                    known_skip_obs = False
                    continue

                if not ego_needs_obs and not other_needs_obs:
                    binding.vec_set_skip_observations(batch_env.c_envs, 1)
                    if not known_skip_obs and observed_other_planner and other_is_c_native:
                        known_skip_obs = True
                        if self.config.batch_size == "auto":
                            batch_size, c_workers = self._resolve_wavefront_params(
                                total_n, skip_observations=True
                            )
                elif not other_is_c_native and not other_needs_obs and ego_needs_obs and batch_env.observations.size > 0:
                    binding.vec_set_obs_ego_only_per_env(batch_env.c_envs, ego_action_indices)

                # Parallel C++ map preload + batched wavefront adapter when all ego planners are SMARTPlanners
                smart_adapter = None
                if len(valid_slots) >= 2:
                    from pufferlib.planning.smart import (
                        SMARTPlanner as _SMARTPlannerCls,
                        _WavefrontSMARTAdapter,
                        _preload_smart_maps_batch,
                    )

                    p0 = ego_planners[valid_slots[0]]
                    if type(p0) is _SMARTPlannerCls and all(
                        type(ego_planners[i]) is _SMARTPlannerCls
                        and ego_planners[i].map_codebook is p0.map_codebook
                        and ego_planners[i].config.num_historical_steps == p0.config.num_historical_steps
                        for i in valid_slots
                    ):
                        to_load_slots = [i for i in valid_slots if not ego_planners[i]._map_loaded]
                        if to_load_slots:
                            bpaths = []
                            for i in to_load_slots:
                                pi = ego_planners[i]
                                penv = pi.env
                                midx = pi.map_env_index
                                mid = penv.map_ids[midx] if hasattr(penv, "map_ids") and len(penv.map_ids) > midx else 0
                                bpaths.append(os.path.join(penv.data_root, penv.split, f"map_{mid:06d}.bin"))
                            loaded = _preload_smart_maps_batch(
                                bpaths, p0.map_codebook, T_hist=int(p0.config.num_historical_steps)
                            )
                            for i, (bkey, mdata, objs) in zip(to_load_slots, loaded):
                                if bkey is not None and mdata is not None:
                                    pi = ego_planners[i]
                                    pi.map_data = mdata
                                    pi._scenario_objects = objs
                                    pi._map_loaded = True
                                    pi._loaded_bin_key = bkey
                        if not is_discrete:
                            smart_adapter = _WavefrontSMARTAdapter.try_create(
                                batch_env, ego_planners, valid_slots, ego_action_indices
                            )

                batch_state = binding.vec_eval_batch_create(
                    batch_env.c_envs,
                    ego_action_indices,
                    int(self.config.episode_length),
                    should_end_on_done,
                    int(batch_env.report_interval),
                )
                active_mask = np.zeros((B,), dtype=np.uint8)
                for i in valid_slots:
                    active_mask[i] = 1
                failed_slots: set[int] = set()
                plan_time_ms = np.zeros((B,), dtype=np.float64)
                ego_action_list = ego_action_indices.tolist()
                has_obs_buf = batch_env.observations.size > 0
                pass_ego_obs = has_obs_buf and ego_needs_obs
                pass_other_obs = has_obs_buf and other_needs_obs
                neutral_fill = neutral_disc_idx if is_discrete else 0.0
                valid_slots_set = set(valid_slots)
                ego_obs_views = [
                    sub_views[i].observations[ego_action_list[i]] if (pass_ego_obs and i in valid_slots_set) else None
                    for i in range(B)
                ]
                _perf_counter = time.perf_counter

                for step_idx in range(self.config.episode_length):
                    active_indices = np.flatnonzero(active_mask).tolist()
                    if not active_indices:
                        break

                    if smart_adapter is not None:
                        sa_res = smart_adapter.step(step_idx, active_mask)
                        if sa_res is None:
                            smart_adapter = None
                            if step_idx > 0 and other_is_c_native and not other_needs_obs:
                                binding.vec_set_skip_observations(batch_env.c_envs, 0)
                                binding.vec_compute_observations(batch_env.c_envs)
                        else:
                            if step_idx == 0 and other_is_c_native and not other_needs_obs:
                                binding.vec_set_skip_observations(batch_env.c_envs, 1)
                            ego_acts_b, sa_slots, per_env_ms, sa_failed = sa_res
                            for fi in sa_failed:
                                orig_local = loaded_slots[fi]
                                log.error(
                                    "Error evaluating map %d (ID %d) in batched SMART wavefront",
                                    idx + orig_local,
                                    chunk_map_ids[orig_local],
                                )
                                active_mask[fi] = 0
                                failed_slots.add(fi)
                                sub_views[fi].actions.fill(neutral_fill)
                            for k_sa, i in enumerate(sa_slots):
                                sv = sub_views[i]
                                sv.tick = step_idx
                                ego_a = ego_action_list[i]
                                om = other_selectors[i]
                                if not other_is_c_native and om is None:
                                    sv.actions.fill(neutral_fill)
                                sv.actions[ego_a] = ego_acts_b[k_sa]
                                plan_time_ms[i] += per_env_ms
                                if om is not None:
                                    orig_local = loaded_slots[i]
                                    try:
                                        other_obs = sv.observations[om] if pass_other_obs else None
                                        other_act = other_planners[i].plan(current_step=step_idx, obs=other_obs)
                                        if isinstance(other_act, np.ndarray) and other_act.ndim == 2:
                                            sv.actions[om] = other_act
                                        else:
                                            sv.actions[om] = np.atleast_2d(other_act)
                                    except Exception:
                                        log.exception(
                                            "Error evaluating map %d (ID %d)",
                                            idx + orig_local,
                                            chunk_map_ids[orig_local],
                                        )
                                        active_mask[i] = 0
                                        failed_slots.add(i)
                                        sv.actions.fill(neutral_fill)
                            if not active_mask.any():
                                break
                            n_rem = binding.vec_eval_batch_step(
                                batch_state, None, None, active_mask, step_idx, c_workers,
                                None, None, None, None,
                            )
                            if failed_slots:
                                for fi in failed_slots:
                                    active_mask[fi] = 0
                            if n_rem == 0 or not active_mask.any():
                                break
                            continue

                    for i in active_indices:
                        sv = sub_views[i]
                        sv.tick = step_idx
                        ego_a = ego_action_list[i]
                        om = other_selectors[i]
                        if not other_is_c_native and om is None:
                            sv.actions.fill(neutral_fill)
                        ego_obs_i = ego_obs_views[i]
                        orig_local = loaded_slots[i]
                        try:
                            t0 = _perf_counter()
                            act = ego_planners[i].plan(
                                current_step=step_idx, obs=ego_obs_i, extract_trajectories=False
                            )
                            plan_time_ms[i] += (_perf_counter() - t0) * 1000.0
                            if is_discrete:
                                sv.actions[ego_a] = int(np.asarray(act).reshape(-1)[0])
                            else:
                                sv.actions[ego_a] = act

                            if om is not None:
                                other_obs = sv.observations[om] if pass_other_obs else None
                                other_act = other_planners[i].plan(current_step=step_idx, obs=other_obs)
                                if is_discrete:
                                    sv.actions[om] = np.asarray(other_act, dtype=np.int32).reshape(
                                        sv.actions[om].shape
                                    )
                                elif isinstance(other_act, np.ndarray) and other_act.ndim == 2:
                                    sv.actions[om] = other_act
                                else:
                                    sv.actions[om] = np.atleast_2d(other_act)
                        except Exception:
                            log.exception(
                                "Error evaluating map %d (ID %d)",
                                idx + orig_local,
                                chunk_map_ids[orig_local],
                            )
                            active_mask[i] = 0
                            failed_slots.add(i)
                            sv.actions.fill(neutral_fill)
                            continue

                    if not active_mask.any():
                        break

                    n_rem = binding.vec_eval_batch_step(
                        batch_state,
                        None,
                        None,
                        active_mask,
                        step_idx,
                        c_workers,
                        None,
                        None,
                        None,
                        None,
                    )
                    if failed_slots:
                        for fi in failed_slots:
                            active_mask[fi] = 0
                    if n_rem == 0 or not active_mask.any():
                        break

                raw_results = binding.vec_eval_batch_finalize(batch_state)
                del batch_state

                valid_set = set(valid_slots) - failed_slots
                slot_to_env_i = {loaded_slots[i]: i for i in range(B)}
                for local_k in range(chunk_end - idx):
                    env_i = slot_to_env_i.get(local_k)
                    if env_i is None or env_i not in valid_set:
                        log.warning("  Skipped map %d (ID=%d)", idx + local_k, chunk_map_ids[local_k])
                        continue
                    metrics = self._build_metrics_from_c_batch_item(
                        raw_results[env_i],
                        component_names,
                        all_collision_snapshots,
                        extra_planning_time_ms=float(plan_time_ms[env_i]),
                    )
                    self.all_metrics.append(metrics)

                self._print_dashboard(force=(chunk_end == total_n))
            finally:
                for i in range(B):
                    self._safe_close_planner(ego_planners[i])
                    self._safe_close_planner(other_planners[i])
                batch_env.close()

            idx = chunk_end

    def run_batched(
        self,
        map_ids: List[int],
        batch_planner: Any,
        ego_agent_indices: Optional[Dict[int, int]] = None,
        *,
        batch_size: Union[int, str, None] = None,
        c_workers: Union[int, str, None] = None,
    ) -> Dict[str, Any]:
        """Run high-throughput closed-loop evaluation with a batched custom model.

        Synchronizes up to ``batch_size`` maps per chunk inside a single batched ``Drive``,
        parallelizes all C simulation work (map loading, resets, IDM/Expert traffic, observations,
        snapshots, stepping, and metric capture) across C worker threads, and invokes
        ``batch_planner.plan_batch(...)`` once per timestep with all active maps at once.

        Args:
            map_ids: List of map IDs to evaluate.
            batch_planner: Instance of ``BatchPlanner`` (or duck-typed object exposing
                ``plan_batch(current_step, active_mask, obs=..., snapshots=...)`` and
                optional ``reset_batch(env, map_ids, ego_action_indices)`` / ``close_batch()``).
            ego_agent_indices: Optional dict mapping map_id -> ego entity index.
            batch_size: Override wavefront chunk size (default: ``self.config.batch_size``).
            c_workers: Override C worker thread count (default: ``self.config.num_workers``).

        Returns:
            Summary statistics dictionary (identical schema to ``Evaluator.run()``).
        """
        if not map_ids:
            raise ValueError("map_ids must be provided and non-empty")
        for mid in map_ids:
            if mid < 0:
                raise ValueError(f"map_id must be non-negative, got {mid}")

        if ego_agent_indices is None:
            ego_agent_indices = self._load_manifest()

        self._total_maps = len(map_ids)
        self._start_time = time.perf_counter()
        self._last_dashboard_render = 0.0
        total_start = self._start_time
        all_collision_snapshots: List[Dict[str, Any]] = []

        needs_obs = bool(getattr(batch_planner, "requires_observations", True))
        needs_snaps = bool(getattr(batch_planner, "requires_snapshots", not needs_obs))
        c_native_traffic = self._extract_c_native_traffic_cfg()
        known_skip_obs = (not needs_obs) and (c_native_traffic is not None)

        eff_bs, eff_cw = self._resolve_wavefront_params(
            len(map_ids),
            batch_size_override=batch_size,
            c_workers_override=c_workers,
            skip_observations=known_skip_obs,
        )
        self.resolved_num_workers = eff_cw
        should_end_on_done = 1 if self.config.goal_behavior >= 2 else 0
        is_discrete = self.config.action_type == "discrete"
        neutral_disc_idx = self._discrete_neutral_index() if is_discrete else 0
        component_names = Drive.REWARD_COMPONENT_NAMES
        ego_reqs = [int(ego_agent_indices.get(mid, 0)) for mid in map_ids]

        log.info(
            "Running batched Evaluator (batch_size=%d, c_workers=%d, skip_obs=%s, snapshots=%s, %d maps)",
            eff_bs,
            eff_cw,
            known_skip_obs,
            needs_snaps,
            len(map_ids),
        )

        chunk_start = 0
        total_n = len(map_ids)
        while chunk_start < total_n:
            chunk_end = min(chunk_start + eff_bs, total_n)
            chunk_map_ids = map_ids[chunk_start:chunk_end]
            chunk_ego_reqs = ego_reqs[chunk_start:chunk_end]

            env_kwargs = self._build_wavefront_drive_kwargs(
                chunk_map_ids, chunk_ego_reqs, eff_cw, skip_observations=known_skip_obs
            )
            try:
                batch_env = Drive(**env_kwargs)
            except ValueError as exc:
                if "No active agents found" in str(exc):
                    for k in range(chunk_start, chunk_end):
                        log.warning("  Skipped map %d (ID=%d)", k, map_ids[k])
                    chunk_start = chunk_end
                    continue
                raise

            B = batch_env.num_envs
            loaded_slots = batch_env.loaded_map_slots
            other_planners: List[Any] = [None] * B
            sub_views: List[_SubDriveView] = []
            reset_batch_called = False
            retry_with_obs = False

            try:
                if is_discrete:
                    batch_env.actions.fill(neutral_disc_idx)
                binding.vec_set_skip_observations(batch_env.c_envs, 1)
                batch_env.reset()

                need_sub_views = (c_native_traffic is None) or any(
                    chunk_ego_reqs[loaded_slots[i]] != 0 for i in range(B)
                )
                ego_action_indices = np.full((B,), -1, dtype=np.int32)
                valid_slots: List[int] = []
                if need_sub_views:
                    sub_handles, sub_cap = binding.vec_create_subview_handles(batch_env.c_envs)
                    for i in range(B):
                        orig_local = loaded_slots[i]
                        req_ego = chunk_ego_reqs[orig_local]
                        sv = _SubDriveView(batch_env, sub_handles[i], sub_cap, i, human_agent_idx=req_ego)
                        sub_views.append(sv)
                        if req_ego == 0:
                            ego_action_indices[i] = 0
                            valid_slots.append(i)
                        else:
                            active_idx = binding.vec_get_active_agent_indices(sv.c_envs, 0)
                            try:
                                pos = list(active_idx).index(req_ego)
                            except ValueError:
                                log.warning(
                                    "Ego entity %d not in active agents for map %d, skipping",
                                    req_ego,
                                    chunk_map_ids[orig_local],
                                )
                                continue
                            ego_action_indices[i] = pos
                            valid_slots.append(i)
                else:
                    ego_action_indices.fill(0)
                    valid_slots = list(range(B))

                if not valid_slots:
                    for k in range(chunk_start, chunk_end):
                        log.warning("  Skipped map %d (ID=%d)", k, map_ids[k])
                    chunk_start = chunk_end
                    continue

                observed_other_planner = c_native_traffic is not None
                if c_native_traffic is not None:
                    t_type, t_sub = c_native_traffic
                    if t_type == "idm":
                        binding.vec_configure_idm_traffic_batch(
                            batch_env.c_envs,
                            ego_action_indices,
                            float(t_sub.get("target_velocity", 15.0)),
                            float(t_sub.get("min_gap", 1.0)),
                            float(t_sub.get("headway_time", 1.5)),
                            float(t_sub.get("accel_max", 1.0)),
                            float(t_sub.get("decel_max", 2.0)),
                        )
                    elif t_type == "expert":
                        binding.vec_configure_expert_traffic_batch(
                            batch_env.c_envs, ego_action_indices
                        )
                    other_is_c_native = True
                else:
                    other_is_c_native = True
                    for i in valid_slots:
                        sv = sub_views[i]
                        if sv.num_agents > 1:
                            op = self.other_planner_factory(sv, self.config.action_config, int(ego_action_indices[i]))
                            other_planners[i] = op
                            observed_other_planner = True
                            if getattr(type(op), "plan", None) not in _C_NATIVE_TRAFFIC_PLANS:
                                other_is_c_native = False

                if needs_obs or not other_is_c_native:
                    if batch_env.observations.size == 0:
                        known_skip_obs = False
                        retry_with_obs = True
                    else:
                        if other_is_c_native:
                            binding.vec_set_obs_ego_only_per_env(batch_env.c_envs, ego_action_indices)
                        else:
                            binding.vec_set_obs_ego_only(batch_env.c_envs, -1)
                        binding.vec_set_skip_observations(batch_env.c_envs, 0)
                        binding.vec_compute_observations(batch_env.c_envs)
                elif not known_skip_obs and observed_other_planner:
                    known_skip_obs = True

                if retry_with_obs:
                    continue

                other_selectors: List[Any] = [None] * B
                if not other_is_c_native:
                    for i in valid_slots:
                        op_i = other_planners[i]
                        n_ag = sub_views[i].num_agents
                        if op_i is not None and n_ag > 1:
                            if getattr(type(op_i), "plan", None) not in _C_NATIVE_TRAFFIC_PLANS:
                                ea = int(ego_action_indices[i])
                                if ea == 0:
                                    other_selectors[i] = slice(1, None)
                                elif ea == n_ag - 1:
                                    other_selectors[i] = slice(0, -1)
                                else:
                                    m = np.ones(n_ag, dtype=bool)
                                    m[ea] = False
                                    other_selectors[i] = m

                if hasattr(batch_planner, "reset_batch") and callable(batch_planner.reset_batch):
                    batch_planner.reset_batch(batch_env, list(batch_env.map_ids), ego_action_indices)
                    reset_batch_called = True

                batch_state = binding.vec_eval_batch_create(
                    batch_env.c_envs,
                    ego_action_indices,
                    int(self.config.episode_length),
                    should_end_on_done,
                    int(batch_env.report_interval),
                )
                active_mask = np.zeros((B,), dtype=np.uint8)
                for i in valid_slots:
                    active_mask[i] = 1

                ego_obs_buf = (
                    np.empty((B, batch_env.num_obs), dtype=np.float32) if needs_obs else None
                )
                if needs_snaps:
                    max_ag = max(
                        1,
                        max(
                            int(batch_env.agent_offsets[i + 1] - batch_env.agent_offsets[i])
                            for i in range(B)
                        ),
                    )
                    snap_buf = np.empty((B, max_ag, 8), dtype=np.float32)
                    counts_buf = np.empty((B,), dtype=np.int32)
                    goals_buf = np.empty((B, 2), dtype=np.float64)
                    snap_dict = {"agents": snap_buf, "counts": counts_buf, "ego_goals": goals_buf}
                else:
                    snap_buf = counts_buf = goals_buf = snap_dict = None

                binding.vec_eval_batch_gather_inputs(
                    batch_state, active_mask, ego_obs_buf, snap_buf, counts_buf, goals_buf
                )
                plan_time_ms = np.zeros((B,), dtype=np.float64)

                for step_idx in range(self.config.episode_length):
                    n_active = int(active_mask.sum())
                    if n_active == 0:
                        break
                    t0 = time.perf_counter()
                    ego_actions = batch_planner.plan_batch(
                        step_idx,
                        active_mask.view(np.bool_),
                        obs=ego_obs_buf,
                        snapshots=snap_dict,
                    )
                    step_plan_ms = (time.perf_counter() - t0) * 1000.0
                    per_env_ms = step_plan_ms / float(n_active)
                    plan_time_ms[active_mask != 0] += per_env_ms

                    if is_discrete:
                        ego_actions_c = np.ascontiguousarray(ego_actions, dtype=np.int32).reshape(B)
                    else:
                        ego_actions_c = np.ascontiguousarray(ego_actions, dtype=np.float32).reshape(B, 2)

                    if not other_is_c_native:
                        for i in np.flatnonzero(active_mask).tolist():
                            om = other_selectors[i]
                            if om is not None:
                                sv = sub_views[i]
                                other_act = other_planners[i].plan(
                                    current_step=step_idx, obs=sv.observations[om]
                                )
                                if is_discrete:
                                    sv.actions[om] = np.asarray(other_act, dtype=np.int32).reshape(sv.actions[om].shape)
                                elif isinstance(other_act, np.ndarray) and other_act.ndim == 2:
                                    sv.actions[om] = other_act
                                else:
                                    sv.actions[om] = np.atleast_2d(other_act)

                    n_rem = binding.vec_eval_batch_step(
                        batch_state,
                        ego_actions_c,
                        None,
                        active_mask,
                        step_idx,
                        eff_cw,
                        ego_obs_buf,
                        snap_buf,
                        counts_buf,
                        goals_buf,
                    )
                    if n_rem == 0:
                        break

                raw_results = binding.vec_eval_batch_finalize(batch_state)
                del batch_state

                valid_set = set(valid_slots)
                slot_to_env_i = {loaded_slots[i]: i for i in range(B)}
                for local_k in range(chunk_end - chunk_start):
                    env_i = slot_to_env_i.get(local_k)
                    if env_i is None or env_i not in valid_set:
                        log.warning("  Skipped map %d (ID=%d)", chunk_start + local_k, chunk_map_ids[local_k])
                        continue
                    metrics = self._build_metrics_from_c_batch_item(
                        raw_results[env_i],
                        component_names,
                        all_collision_snapshots,
                        extra_planning_time_ms=float(plan_time_ms[env_i]),
                    )
                    self.all_metrics.append(metrics)

                self._print_dashboard(force=(chunk_end == total_n))
            finally:
                if reset_batch_called and hasattr(batch_planner, "close_batch") and callable(batch_planner.close_batch):
                    try:
                        batch_planner.close_batch()
                    except Exception:
                        log.exception("Error in batch_planner.close_batch()")
                for i in range(B):
                    self._safe_close_planner(other_planners[i])
                batch_env.close()

            chunk_start = chunk_end

        total_time = time.perf_counter() - total_start
        writer = MetricsWriter(self.config.output_dir)
        per_map_path = writer.write_per_map(self.all_metrics)
        writer.write_summary(self.all_metrics)
        summary = writer.compute_summary_dict(self.all_metrics)
        summary["total_time_s"] = total_time
        log.info("Results: %s", per_map_path)

        if all_collision_snapshots:
            import json
            snap_path = os.path.join(self.config.output_dir, "collision_snapshots.json")
            with open(snap_path, "w") as f:
                json.dump(all_collision_snapshots, f, indent=2)
            log.info("Collision snapshots: %s (%d collisions)", snap_path, len(all_collision_snapshots))

        return summary

    def run(self, map_ids: List[int], ego_agent_indices: Optional[Dict[int, int]] = None) -> Dict[str, Any]:
        """
        Run evaluation on specified maps sequentially.

        Args:
            map_ids: List of specific map IDs to evaluate.
            ego_agent_indices: Optional dict mapping map_id -> ego_agent_idx.
                If None, attempts to load from manifest.csv in the split directory.
                If no manifest found, defaults to 0 for all maps.

        Returns:
            Summary statistics dictionary
        """
        if not map_ids:
            raise ValueError("map_ids must be provided and non-empty")

        # Load ego agent indices from manifest if not provided
        if ego_agent_indices is None:
            ego_agent_indices = self._load_manifest()

        self._total_maps = len(map_ids)
        self._start_time = time.perf_counter()
        self._last_dashboard_render = 0.0
        total_start = self._start_time
        all_collision_snapshots = []

        pool_size = self._resolve_num_workers(map_ids)
        self.resolved_num_workers = pool_size

        explicit_wavefront = (
            not isinstance(self.config.batch_size, str) and int(self.config.batch_size) > 1
        )
        if (
            self._can_use_c_thread_pool()
            and hasattr(binding, "eval_maps_batch")
            and self._can_use_pure_c_batch()
        ):
            self._run_pure_c_batch(map_ids, ego_agent_indices, pool_size, all_collision_snapshots)
        elif (pool_size <= 1 or explicit_wavefront) and self._can_use_wavefront_eval(map_ids):
            self._run_custom_wavefront_batch(map_ids, ego_agent_indices, all_collision_snapshots)
        elif pool_size <= 1:
            for map_idx, map_id in enumerate(map_ids):
                ego_idx = ego_agent_indices.get(map_id, 0)
                metrics, snapshots = self._evaluate_map(map_idx, map_id, ego_agent_idx=ego_idx)
                all_collision_snapshots.extend(snapshots)
                if metrics is not None:
                    self.all_metrics.append(metrics)
                else:
                    log.warning("  Skipped map %d (ID=%d)", map_idx, map_id)
                self._print_dashboard(force=(map_idx == self._total_maps - 1))
        elif self._can_use_c_thread_pool():
            log.info(
                "Running Evaluator across %d GIL-free C threads (%d maps)",
                pool_size,
                len(map_ids),
            )
            # LPT scheduling by .bin file size minimizes tail stragglers on uneven maps;
            # results are still aggregated strictly in original map_ids order.
            data_root = os.environ.get("DRIVE_BINARIES_DATA_ROOT", "")
            split_dir = os.path.join(data_root, self.config.split)
            tasks = [
                (map_idx, map_id, ego_agent_indices.get(map_id, 0))
                for map_idx, map_id in enumerate(map_ids)
            ]
            if os.path.isdir(split_dir) and len(tasks) > pool_size:
                def _bin_size(t):
                    try:
                        return os.stat(os.path.join(split_dir, f"map_{t[1]:06d}.bin")).st_size
                    except OSError:
                        return 0
                scheduled_tasks = sorted(tasks, key=lambda t: (-_bin_size(t), t[0]))
            else:
                scheduled_tasks = tasks

            ordered_results: List[Any] = [None] * len(map_ids)
            saved_env = {k: os.environ.get(k) for k in _WORKER_THREAD_ENV_KEYS}

            def _run_one_thread(task):
                m_idx, m_id, e_idx = task
                res = self._evaluate_map(m_idx, m_id, ego_agent_idx=e_idx)
                if res is None:
                    return m_idx, None, []
                return m_idx, res[0], res[1]

            try:
                for k in _WORKER_THREAD_ENV_KEYS:
                    os.environ[k] = "1"
                with ThreadPoolExecutor(max_workers=pool_size) as ex:
                    for m_idx, metrics, snapshots in ex.map(_run_one_thread, scheduled_tasks):
                        ordered_results[m_idx] = (metrics, snapshots)
            finally:
                for k, old_val in saved_env.items():
                    if old_val is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = old_val

            for map_idx, res in enumerate(ordered_results):
                metrics, snapshots = res
                all_collision_snapshots.extend(snapshots)
                if metrics is not None:
                    self.all_metrics.append(metrics)
                else:
                    log.warning("  Skipped map %d (ID=%d)", map_idx, map_ids[map_idx])
            self._print_dashboard(force=True)
        else:
            log.info(
                "Running Evaluator across %d CPU workers (OMP_NUM_THREADS=1 per worker, %d maps)",
                pool_size,
                len(map_ids),
            )
            tasks = [
                (map_idx, map_id, ego_agent_indices.get(map_id, 0))
                for map_idx, map_id in enumerate(map_ids)
            ]
            ordered_results: List[Any] = [None] * len(map_ids)
            saved_env = {k: os.environ.get(k) for k in _WORKER_THREAD_ENV_KEYS}
            ctx = mp.get_context("spawn")
            try:
                for k in _WORKER_THREAD_ENV_KEYS:
                    os.environ[k] = "1"
                pool = ctx.Pool(
                    processes=pool_size,
                    initializer=_evaluator_worker_init,
                    initargs=(self.config, self.ego_planner_factory, self.other_planner_factory),
                )
            finally:
                for k, old_val in saved_env.items():
                    if old_val is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = old_val

            chunksize = max(1, len(tasks) // (pool_size * 4))
            try:
                for res in pool.imap_unordered(_evaluator_worker_run, tasks, chunksize=chunksize):
                    ordered_results[res[0]] = res
                pool.close()
                pool.join()
            except BaseException:
                pool.terminate()
                pool.join()
                raise

            # Aggregate strictly in original map_ids order for deterministic parity
            for map_idx, res in enumerate(ordered_results):
                _, metrics, snapshots, step_unc, hybrid_entries = res
                all_collision_snapshots.extend(snapshots)
                if step_unc:
                    al_s, ep_s, vv_s, rw_s = step_unc
                    self._step_aleatoric_all.extend(al_s)
                    self._step_epistemic_all.extend(ep_s)
                    self._step_value_variance_all.extend(vv_s)
                    self._step_rewards_all.extend(rw_s)
                if hybrid_entries:
                    self._hybrid_map_data.extend(hybrid_entries)
                if metrics is not None:
                    self.all_metrics.append(metrics)
                else:
                    log.warning("  Skipped map %d (ID=%d)", map_idx, map_ids[map_idx])
            self._print_dashboard(force=True)

        total_time = time.perf_counter() - total_start

        writer = MetricsWriter(self.config.output_dir)
        per_map_path = writer.write_per_map(self.all_metrics)
        summary_path = writer.write_summary(self.all_metrics)
        summary = writer.compute_summary_dict(self.all_metrics)
        summary["total_time_s"] = total_time

        log.info("Results: %s", per_map_path)

        # Save collision snapshots for diagnostics
        if all_collision_snapshots:
            import json
            snap_path = os.path.join(self.config.output_dir, "collision_snapshots.json")
            with open(snap_path, "w") as f:
                json.dump(all_collision_snapshots, f, indent=2)
            log.info("Collision snapshots: %s (%d collisions)", snap_path, len(all_collision_snapshots))

        # Generate uncertainty correlation plots (per-step data)
        if self.config.compute_uncertainty and self._step_rewards_all:
            rw = np.array(self._step_rewards_all)
            al = np.array(self._step_aleatoric_all) if self._step_aleatoric_all else None
            ep = np.array(self._step_epistemic_all) if self._step_epistemic_all else None
            vv = np.array(self._step_value_variance_all) if self._step_value_variance_all else None
            if al is not None and len(al) == len(rw):
                plot_uncertainty_correlation(
                    self._step_rewards_all, list(al),
                    list(ep) if ep is not None and len(ep) == len(rw) else None,
                    self.config.output_dir,
                    value_variance=list(vv) if vv is not None and len(vv) == len(rw) else None,
                )
                # Log correlations
                if len(rw) > 2:
                    corr_al = np.corrcoef(al, rw)[0, 1]
                    log.info("Aleatoric-Reward correlation: rho=%.3f", corr_al)
                if ep is not None and len(ep) == len(rw) and len(rw) > 2:
                    corr_ep = np.corrcoef(ep, rw)[0, 1]
                    log.info("Epistemic-Reward correlation:  rho=%.3f", corr_ep)
                if vv is not None and len(vv) == len(rw) and len(rw) > 2:
                    corr_vv = np.corrcoef(vv, rw)[0, 1]
                    log.info("Value-Variance-Reward correlation: rho=%.3f", corr_vv)

        # Aggregate hybrid planner diagnostics
        if self._hybrid_map_data:
            self._save_hybrid_summary()

        return summary

    def _evaluate_map(self, map_idx: int, map_id: int, ego_agent_idx: int = 0) -> Optional[MapMetrics]:
        """Evaluate a single map and return metrics.

        Args:
            map_idx: Sequential index in this evaluation run.
            map_id: Map ID in the split.
            ego_agent_idx: Which active agent to treat as ego (position in active_agent_indices).
        """
        map_start_time = time.perf_counter()
        env = None
        ego_planner = None
        other_planner = None
        try:
            # Create environment
            env = self._create_env(map_id, human_agent_idx=ego_agent_idx)
            if env is None:
                return None, []

            pure_c_cfg = self._extract_pure_c_config()
            if pure_c_cfg is not None and hasattr(binding, "vec_set_skip_observations"):
                binding.vec_set_skip_observations(env.c_envs, 1)

            # Reset and get agent count
            obs, _ = env.reset()
            num_agents = env.num_agents
            actual_map_id = env.map_ids[0] if env.map_ids else -1

            # Map entity index from manifest → active agent position
            if ego_agent_idx != 0:
                active_indices = binding.vec_get_active_agent_indices(env.c_envs, 0)
                if active_indices:
                    try:
                        ego_agent_idx = list(active_indices).index(ego_agent_idx)
                    except ValueError:
                        log.warning("Ego entity %d not in active agents for map %d, skipping", ego_agent_idx, map_id)
                        env.close()
                        env = None
                        return None, []

            # Fast zero-Python-loop C path for known pure-C registry configs (IDM/CV/PDM vs IDM/CV):
            # skips unused observation construction on reset and skips 15-clone DriveBatch allocation for PDM.
            if pure_c_cfg is not None:
                MOVEMENT_DYNAMICS = 0
                MOVEMENT_IDM = 1
                planner_type = pure_c_cfg["planner_type"]
                p_sub = pure_c_cfg["planner_cfg"]
                traffic_type = pure_c_cfg["traffic_type"]
                t_sub = pure_c_cfg["traffic_cfg"]

                # Configure traffic agents first (exact same call order as create_traffic_controller -> create_ego_planner)
                if num_agents > 1 and traffic_type == "idm":
                    other_indices = [i for i in range(num_agents) if i != ego_agent_idx]
                    binding.vec_set_movement_mode(env.c_envs, other_indices, MOVEMENT_IDM)
                    binding.vec_set_idm_target_velocity(
                        env.c_envs, other_indices, float(t_sub.get("target_velocity", 15.0))
                    )
                    binding.vec_set_idm_params(
                        env.c_envs,
                        float(t_sub.get("min_gap", 1.0)),
                        float(t_sub.get("headway_time", 1.5)),
                        float(t_sub.get("accel_max", 1.0)),
                        float(t_sub.get("decel_max", 2.0)),
                    )

                metrics = MapMetrics(map_id=actual_map_id)
                component_names = getattr(env, "REWARD_COMPONENT_NAMES", ())
                component_totals = np.zeros(len(component_names), dtype=np.float64)
                component_totals_raw = np.zeros(len(component_names), dtype=np.float64)
                should_end_on_done = 1 if self.config.goal_behavior >= 2 else 0

                if planner_type == "pdm":
                    from pufferlib.planning.registry import _build_pdm_config

                    pdm_ep_len = int(pure_c_cfg.get("pdm_episode_length", 91))
                    pdm_cfg = _build_pdm_config(p_sub, pdm_ep_len)
                    max_vel_ms = pdm_cfg.max_velocity if pdm_cfg.max_velocity > 0 else pdm_cfg.max_velocity_kmh / 3.6
                    vels = np.array(
                        [frac * max_vel_ms for frac in pdm_cfg.velocity_fractions for _ in pdm_cfg.lateral_offsets],
                        dtype=np.float32,
                    )
                    offs = np.array(
                        [off for _ in pdm_cfg.velocity_fractions for off in pdm_cfg.lateral_offsets],
                        dtype=np.float32,
                    )
                    binding.vec_set_movement_mode(env.c_envs, [ego_agent_idx], MOVEMENT_IDM)
                    binding.vec_set_idm_params(
                        env.c_envs,
                        pdm_cfg.idm_min_gap,
                        pdm_cfg.idm_headway_time,
                        pdm_cfg.idm_accel_max,
                        pdm_cfg.idm_decel_max,
                    )
                    other_mode = MOVEMENT_IDM if pdm_cfg.proposal_other_planner == "idm" else MOVEMENT_DYNAMICS
                    target_speed_norm = (pdm_cfg.target_speed_kmh / 3.6) / 100.0
                    ep_res = binding.vec_eval_episode_pdm(
                        env.c_envs,
                        ego_agent_idx,
                        self.config.episode_length,
                        should_end_on_done,
                        int(env.report_interval),
                        vels,
                        offs,
                        other_mode,
                        int(pdm_cfg.horizon),
                        float(target_speed_norm),
                        component_totals if len(component_names) > 0 else None,
                        component_totals_raw if len(component_names) > 0 else None,
                        0,
                        int(pdm_cfg.episode_length),
                    )
                else:
                    if planner_type == "idm":
                        binding.vec_set_movement_mode(env.c_envs, [ego_agent_idx], MOVEMENT_IDM)
                        binding.vec_set_idm_target_velocity(
                            env.c_envs, [ego_agent_idx], float(p_sub.get("target_velocity", 15.0))
                        )
                        binding.vec_set_idm_params(
                            env.c_envs,
                            float(p_sub.get("min_gap", 1.0)),
                            float(p_sub.get("headway_time", 1.5)),
                            float(p_sub.get("accel_max", 1.0)),
                            float(p_sub.get("decel_max", 2.0)),
                        )
                    ep_res = binding.vec_eval_episode_c_native(
                        env.c_envs,
                        ego_agent_idx,
                        self.config.episode_length,
                        should_end_on_done,
                        int(env.report_interval),
                        component_totals if len(component_names) > 0 else None,
                        component_totals_raw if len(component_names) > 0 else None,
                    )

                collision_snapshots = self._finalize_c_episode_result(
                    env, ego_agent_idx, actual_map_id, metrics,
                    component_names, component_totals, component_totals_raw, ep_res,
                )
                env.close()
                env = None
                metrics.total_time_s = time.perf_counter() - map_start_time
                if len(component_names) > 0:
                    metrics.reward_components = {
                        name: float(component_totals[i]) for i, name in enumerate(component_names)
                    }
                    metrics.reward_components_raw = {
                        name: float(component_totals_raw[i]) for i, name in enumerate(component_names)
                    }
                return metrics, collision_snapshots

            # Create planners
            other_planner = None
            if num_agents > 1:
                other_planner = self.other_planner_factory(env, self.config.action_config, ego_agent_idx)

            ego_planner = self.ego_planner_factory(
                env, self.config.action_config, other_planner, ego_agent_idx
            )

            planners = [ego_planner]
            if other_planner is not None:
                planners.append(other_planner)

            # Setup ensemble for epistemic uncertainty (skip if ego planner has its own)
            ensemble = None
            if self.config.compute_uncertainty and self.config.ensemble_weight_paths:
                if not hasattr(ego_planner, 'ensemble'):
                    ensemble = PolicyEnsemble(
                        self.config.ensemble_weight_paths, env, ego_planner.config,
                        ego_agent_idx=ego_agent_idx,
                    )

            # Setup output directory
            map_output_dir = os.path.join(self.config.output_dir, f"map_{map_id:03d}")
            if self.config.viz or self.config.planner_viz:
                os.makedirs(map_output_dir, exist_ok=True)

            # Compute fixed axis limits
            axis_limits = None
            if self.config.viz:
                initial_state = env.get_state()
                if isinstance(initial_state, list) and initial_state:
                    initial_state = initial_state[0]
                if initial_state:
                    axis_limits = compute_axis_limits_for_ego_and_goal(
                        initial_state, test_agent_idx=ego_agent_idx, padding=30.0
                    )

            # Create metrics
            metrics = MapMetrics(map_id=actual_map_id)
            at_fault_steps = 0
            had_collision = False
            POSITION_HISTORY_LEN = 4
            ego_position_history = deque(maxlen=POSITION_HISTORY_LEN)  # last N (x,y) for lane-change detection
            collision_snapshots = []  # diagnostic collision data
            collision_info = None  # (collision_type, at_fault) for rendering
            step_aleatoric = []
            step_epistemic = []
            step_value_variance = []
            step_rewards = []  # per-step rewards for hybrid diagnostics
            counterfactual_rewards = []  # per-step counterfactual rewards
            collision_step = None  # step at which first collision occurred
            # Per-component reward sums (ego-only). Tracked in float64 to avoid
            # drift on long episodes; converted to dict at end of map.
            component_names = getattr(env, "REWARD_COMPONENT_NAMES", ())
            component_totals = np.zeros(len(component_names), dtype=np.float64)
            # Parallel α-less behavior sums (violation counts, seconds of reversing, etc.).
            component_totals_raw = np.zeros(len(component_names), dtype=np.float64)
            ego_speed_sum = 0.0
            ego_speed_steps = 0

            # Run episode
            need_full_state = bool(self.config.viz or self.config.planner_viz)
            pre_obj_buf = None
            if not need_full_state:
                n_objs = binding.vec_get_num_objects(env.c_envs)
                pre_obj_buf = np.empty((max(1, n_objs), 8), dtype=np.float32)

            final_actions = np.zeros((num_agents, 2), dtype=np.float32)
            other_mask = None
            skip_other_obs_and_plan = False
            if len(planners) > 1 and num_agents > 1:
                other_plan_fn = getattr(type(planners[1]), "plan", None)
                if other_plan_fn in (IDMPlanner.plan, ConstantVelocityPlanner.plan):
                    skip_other_obs_and_plan = True
                else:
                    other_mask = np.ones(num_agents, dtype=bool)
                    other_mask[ego_agent_idx] = False

            use_obs_ego_only = (
                not need_full_state
                and (len(planners) <= 1 or skip_other_obs_and_plan)
                and hasattr(env, "c_envs")
                and hasattr(binding, "vec_set_obs_ego_only")
            )
            if use_obs_ego_only:
                binding.vec_set_obs_ego_only(env.c_envs, ego_agent_idx)

            use_fast_goals_getter = hasattr(env, "c_envs") and hasattr(binding, "vec_get_ego_goals_reached")
            should_end_on_done = self.config.goal_behavior >= 2  # STOP or REMOVE
            extract_trajs = bool(self.config.viz or self.config.planner_viz)
            need_step_components = bool(self.config.viz)

            # Fast C episode runner also works for custom factories returning standard IDM/CV/PDM planners
            if (
                not need_full_state
                and not self.config.compute_uncertainty
                and self._c_fast_path_safe_for_resample()
                and hasattr(env, "c_envs")
                and not hasattr(planners[0], "last_counterfactual_action")
                and not hasattr(planners[0], "_step_planners")
                and (other_planner is None or type(other_planner) in (IDMPlanner, ConstantVelocityPlanner))
            ):
                ep_res = None
                if type(planners[0]) in (IDMPlanner, ConstantVelocityPlanner) and hasattr(binding, "vec_eval_episode_c_native"):
                    ep_res = binding.vec_eval_episode_c_native(
                        env.c_envs,
                        ego_agent_idx,
                        self.config.episode_length,
                        1 if should_end_on_done else 0,
                        int(env.report_interval),
                        component_totals if len(component_names) > 0 else None,
                        component_totals_raw if len(component_names) > 0 else None,
                    )
                elif (
                    type(planners[0]) is PDMPlanner
                    and planners[0]._proposal_other_planner is None
                    and hasattr(binding, "vec_eval_episode_pdm")
                ):
                    pdm_p = planners[0]
                    other_mode = 1 if pdm_p._proposal_other_is_idm else 0
                    target_speed_norm = (pdm_p.config.target_speed_kmh / 3.6) / 100.0
                    ep_res = binding.vec_eval_episode_pdm(
                        env.c_envs,
                        ego_agent_idx,
                        self.config.episode_length,
                        1 if should_end_on_done else 0,
                        int(env.report_interval),
                        pdm_p._vel_array,
                        pdm_p._off_array,
                        other_mode,
                        int(pdm_p.horizon),
                        float(target_speed_norm),
                        component_totals if len(component_names) > 0 else None,
                        component_totals_raw if len(component_names) > 0 else None,
                        0,
                        int(pdm_p.config.episode_length),
                    )
                if ep_res is not None:
                    collision_snapshots = self._finalize_c_episode_result(
                        env, ego_agent_idx, actual_map_id, metrics,
                        component_names, component_totals, component_totals_raw, ep_res,
                    )
                    if hasattr(ego_planner, "close") and callable(ego_planner.close):
                        ego_planner.close()
                    elif hasattr(ego_planner, "batch_env"):
                        ego_planner.batch_env.close()
                    if other_planner is not None and hasattr(other_planner, "close") and callable(other_planner.close):
                        other_planner.close()
                    env.close()
                    metrics.total_time_s = time.perf_counter() - map_start_time
                    if len(component_names) > 0:
                        metrics.reward_components = {
                            name: float(component_totals[i]) for i, name in enumerate(component_names)
                        }
                        metrics.reward_components_raw = {
                            name: float(component_totals_raw[i]) for i, name in enumerate(component_names)
                        }
                    return metrics, collision_snapshots

            step_idx = 0
            done = False
            while not done:
                # Get state before planning (fast C kinematics buffer when viz is off)
                state_before = None
                pre_ego_ent_idx = -1
                pre_ego_x = -10000.0
                pre_ego_y = -10000.0
                pre_ego_vx = 0.0
                pre_ego_vy = 0.0
                if need_full_state:
                    state_before = env.get_state()
                    if isinstance(state_before, list):
                        state_before = state_before[0] if state_before else {}
                else:
                    pre_ego_ent_idx, pre_ego_x, pre_ego_y, pre_ego_vx, pre_ego_vy = (
                        binding.vec_get_eval_step_snapshot(
                            env.c_envs, ego_agent_idx, None if had_collision else pre_obj_buf
                        )
                    )

                # Plan
                final_actions.fill(0.0)
                t0 = time.perf_counter()
                final_actions[ego_agent_idx, :] = planners[0].plan(current_step=step_idx, obs=obs[ego_agent_idx], extract_trajectories=extract_trajs)
                planning_time_ms = (time.perf_counter() - t0) * 1000
                metrics.planning_time_ms += planning_time_ms

                # Compute uncertainty from ego planner logits
                if self.config.compute_uncertainty and hasattr(planners[0], 'last_logits'):
                    step_aleatoric.append(compute_aleatoric(planners[0].last_logits))
                    if ensemble is not None:
                        ensemble_logits, ensemble_values = ensemble.forward_all_with_values(obs[ego_agent_idx])
                        all_logits = [planners[0].last_logits] + ensemble_logits
                        step_epistemic.append(compute_epistemic(all_logits))
                        # Value head variance across ensemble
                        ego_value = getattr(planners[0], 'last_value', None)
                        if ego_value is not None:
                            all_values = [ego_value] + ensemble_values
                            step_value_variance.append(float(np.var(all_values)))

                # Other agents — pass all non-ego observations as batch
                if other_mask is not None:
                    other_obs = obs[other_mask]  # (num_agents-1, obs_dim)
                    other_actions = planners[1].plan(current_step=step_idx, obs=other_obs)  # (num_agents-1, 2) or (2,)
                    other_actions = np.atleast_2d(other_actions)
                    final_actions[other_mask, :] = other_actions

                # Counterfactual step (hybrid planner: step copy with other planner)
                ego_planner = planners[0]
                cf_reward = None
                if hasattr(ego_planner, 'last_counterfactual_action'):
                    MOVEMENT_IDM = 1
                    MOVEMENT_DYNAMICS = 0
                    snapshot = env.create_snapshot()

                    # If counterfactual is PDM, apply its IDM params
                    if ego_planner.last_counterfactual_mode == MOVEMENT_IDM:
                        ego_planner.pdm.apply_best_proposal()
                    binding.vec_set_movement_mode(
                        env.c_envs, [ego_agent_idx], ego_planner.last_counterfactual_mode
                    )

                    cf_actions = final_actions.copy()
                    cf_actions[ego_agent_idx, :] = ego_planner.last_counterfactual_action
                    _, cf_rewards_arr, _, _, _ = env.step(cf_actions)
                    cf_reward = float(cf_rewards_arr[ego_agent_idx])

                    env.restore_snapshot(snapshot)
                    env.free_snapshot(snapshot)

                    # Restore chosen mode
                    chosen_mode = MOVEMENT_IDM if ego_planner._using_pdm else MOVEMENT_DYNAMICS
                    binding.vec_set_movement_mode(env.c_envs, [ego_agent_idx], chosen_mode)

                counterfactual_rewards.append(cf_reward)

                # Step
                obs, rewards, dones, truncs, infos = env.step(final_actions)

                real_reward = float(rewards[ego_agent_idx])
                step_rewards.append(real_reward)

                # Update metrics
                metrics.total_reward += real_reward
                metrics.num_steps += 1

                # Accumulate per-component breakdown for the ego agent only.
                rc_buf = getattr(env, "reward_components", None)
                if rc_buf is not None and len(component_names) > 0:
                    component_totals += rc_buf[ego_agent_idx]
                raw_buf = getattr(env, "reward_components_raw", None)
                step_components_raw = None
                step_components_weighted = None
                if raw_buf is not None and len(component_names) > 0:
                    component_totals_raw += raw_buf[ego_agent_idx]
                    if need_step_components:
                        step_components_raw = raw_buf[ego_agent_idx].copy()
                if need_step_components and rc_buf is not None and len(component_names) > 0:
                    step_components_weighted = rc_buf[ego_agent_idx].copy()

                # Track goal distance (skip if agent is done/removed — obs may be invalid)
                if not dones[ego_agent_idx]:
                    if obs.ndim < 2:
                        obs = np.atleast_2d(obs)
                    metrics.final_goal_distance = math.hypot(
                        float(obs[ego_agent_idx, 0]), float(obs[ego_agent_idx, 1])
                    )

                # Track ego position for lane-change detection
                if need_full_state:
                    if state_before:
                        sb_entities = state_before.get("entities", [])
                        sb_active = state_before.get("active_agent_indices", [])
                        if sb_active and ego_agent_idx < len(sb_active) and sb_active[ego_agent_idx] < len(sb_entities):
                            eb = sb_entities[sb_active[ego_agent_idx]]
                            if eb.get("x", -10000) > -9000:
                                ego_position_history.append((eb["x"], eb["y"]))
                                vx = eb.get("vx", 0.0)
                                vy = eb.get("vy", 0.0)
                                ego_speed_sum += math.hypot(vx, vy)
                                ego_speed_steps += 1
                elif pre_ego_ent_idx >= 0 and pre_ego_x > -9000.0:
                    ego_position_history.append((float(pre_ego_x), float(pre_ego_y)))
                    ego_speed_sum += math.hypot(pre_ego_vx, pre_ego_vy)
                    ego_speed_steps += 1

                # Render / post-step collision classification
                state_after = None
                if need_full_state:
                    state_after = env.get_state()
                    if isinstance(state_after, list):
                        state_after = state_after[0] if state_after else {}

                    if state_after and state_before and not had_collision:
                        after_entities = state_after.get("entities", [])
                        after_active = state_after.get("active_agent_indices", [])
                        if after_active and ego_agent_idx < len(after_active) and after_active[ego_agent_idx] < len(after_entities):
                            ego_after = after_entities[after_active[ego_agent_idx]]
                            if ego_after.get("collision_state", 0) == 1:
                                had_collision = True
                                collision_step = step_idx
                                before_entities = state_before.get("entities", [])
                                before_active = state_before.get("active_agent_indices", [])
                                other_idx = ego_after.get("collided_with_index", -1)
                                if (other_idx >= 0
                                        and other_idx < len(before_entities)
                                        and before_active
                                        and ego_agent_idx < len(before_active)
                                        and before_active[ego_agent_idx] < len(before_entities)):
                                    ego_before = before_entities[before_active[ego_agent_idx]]
                                    other_before = before_entities[other_idx]
                                    ego_col = dict(ego_before,
                                        x=ego_after["collision_x"],
                                        y=ego_after["collision_y"],
                                    )
                                    other_col = dict(other_before,
                                        x=ego_after["collision_other_x"],
                                        y=ego_after["collision_other_y"],
                                    )
                                    ctype = classify_collision(ego_col, other_col)
                                    fault = is_at_fault(
                                        ctype, ego_col, other_col,
                                        entities=before_entities,
                                        ego_position_history=list(ego_position_history),
                                    )
                                    collision_info = {
                                        "type": ctype,
                                        "at_fault": fault,
                                        "ego_x": ego_after["collision_x"],
                                        "ego_y": ego_after["collision_y"],
                                        "other_x": ego_after["collision_other_x"],
                                        "other_y": ego_after["collision_other_y"],
                                        "other_entity_idx": other_idx,
                                    }
                                    if fault:
                                        at_fault_steps += 1
                                    log.debug(
                                        "  COLLISION step=%d type=%s fault=%s other_idx=%d",
                                        step_idx, ctype, fault, other_idx,
                                    )
                                    _keys = ["x", "y", "vx", "vy", "heading", "length", "width"]
                                    snap = {
                                        "map_id": actual_map_id,
                                        "step": step_idx,
                                        "ego": {k: ego_col.get(k, 0) for k in _keys},
                                        "other": {k: other_col.get(k, 0) for k in _keys},
                                        "collision_type": ctype.name if hasattr(ctype, 'name') else str(ctype),
                                        "at_fault": fault,
                                        "ego_position_history": list(ego_position_history),
                                    }
                                    ego_planner = planners[0]
                                    if hasattr(ego_planner, '_using_pdm'):
                                        snap["active_planner"] = "PDM" if ego_planner._using_pdm else "PPO"
                                        snap["epistemic"] = getattr(ego_planner, 'last_epistemic', None)
                                    collision_snapshots.append(snap)
                                else:
                                    log.debug(
                                        "  COLLISION step=%d: no collided_with_index",
                                        step_idx,
                                    )
                elif not had_collision:
                    c_state, other_idx, col_x, col_y, col_ox, col_oy = (
                        binding.vec_get_ego_collision_info(env.c_envs, ego_agent_idx)
                    )
                    if c_state == 1:
                        had_collision = True
                        collision_step = step_idx
                        if 0 <= other_idx < pre_obj_buf.shape[0] and 0 <= pre_ego_ent_idx < pre_obj_buf.shape[0]:
                            er = pre_obj_buf[pre_ego_ent_idx]
                            orr = pre_obj_buf[other_idx]
                            ego_col = {
                                "x": float(col_x), "y": float(col_y),
                                "vx": float(er[2]), "vy": float(er[3]),
                                "heading": float(er[4]), "length": float(er[5]),
                                "width": float(er[6]), "type": int(er[7]),
                            }
                            other_col = {
                                "x": float(col_ox), "y": float(col_oy),
                                "vx": float(orr[2]), "vy": float(orr[3]),
                                "heading": float(orr[4]), "length": float(orr[5]),
                                "width": float(orr[6]), "type": int(orr[7]),
                            }
                            ctype = classify_collision(ego_col, other_col)
                            road_lanes = binding.vec_get_road_lanes(env.c_envs, 0)
                            fault = is_at_fault(
                                ctype, ego_col, other_col,
                                entities=road_lanes,
                                ego_position_history=list(ego_position_history),
                            )
                            collision_info = {
                                "type": ctype,
                                "at_fault": fault,
                                "ego_x": float(col_x),
                                "ego_y": float(col_y),
                                "other_x": float(col_ox),
                                "other_y": float(col_oy),
                                "other_entity_idx": other_idx,
                            }
                            if fault:
                                at_fault_steps += 1
                            log.debug(
                                "  COLLISION step=%d type=%s fault=%s other_idx=%d",
                                step_idx, ctype, fault, other_idx,
                            )
                            _keys = ["x", "y", "vx", "vy", "heading", "length", "width"]
                            snap = {
                                "map_id": actual_map_id,
                                "step": step_idx,
                                "ego": {k: ego_col.get(k, 0) for k in _keys},
                                "other": {k: other_col.get(k, 0) for k in _keys},
                                "collision_type": ctype.name if hasattr(ctype, 'name') else str(ctype),
                                "at_fault": fault,
                                "ego_position_history": list(ego_position_history),
                            }
                            ego_planner = planners[0]
                            if hasattr(ego_planner, '_using_pdm'):
                                snap["active_planner"] = "PDM" if ego_planner._using_pdm else "PPO"
                                snap["epistemic"] = getattr(ego_planner, 'last_epistemic', None)
                            collision_snapshots.append(snap)
                        else:
                            log.debug(
                                "  COLLISION step=%d: no collided_with_index",
                                step_idx,
                            )

                if self.config.viz:
                    traffic_planner = planners[1] if len(planners) > 1 else None
                    self._render_step(
                        map_output_dir, step_idx, state_before, final_actions[ego_agent_idx],
                        planners[0], axis_limits, map_idx, env_reward=real_reward,
                        collision_info=collision_info,
                        traffic_planner=traffic_planner,
                        test_agent_idx=ego_agent_idx,
                        component_names=component_names,
                        step_components_raw=step_components_raw,
                        step_components_weighted=step_components_weighted,
                    )

                # Save planner-specific visualization (PDM proposals, etc.)
                if self.config.planner_viz:
                    ego_planner = planners[0]
                    should_save = (
                        hasattr(ego_planner, 'has_iteration_history') and
                        ego_planner.has_iteration_history and
                        (self.config.iteration_gif_steps is None or step_idx in self.config.iteration_gif_steps)
                    )
                    if should_save:
                        video_path = os.path.join(map_output_dir, f"planner_iter_step_{step_idx:03d}.mp4")
                        ego_planner.save_iteration_video(video_path, state_before, axis_limits)

                step_idx += 1

                # Under non-terminating goal_behavior (RESPAWN / GENERATE_NEW) the env
                # keeps the ego alive after reaching its goal, but the benchmark
                # episode should still end at first ego goal-reach. Detect via the
                # monotonic counter on the ego agent entity (fast scalar getter).
                ego_reached_goal = False
                if use_fast_goals_getter:
                    ego_reached_goal = binding.vec_get_ego_goals_reached(env.c_envs, ego_agent_idx) > 0.0
                elif hasattr(env, 'get_agent_log'):
                    try:
                        _ego_log = env.get_agent_log(ego_agent_idx)
                        if isinstance(_ego_log, dict) and _ego_log.get("goals_reached_this_episode", 0) > 0:
                            ego_reached_goal = True
                    except Exception:
                        pass
                if (truncs[ego_agent_idx]
                        or step_idx >= self.config.episode_length
                        or (should_end_on_done and dones[ego_agent_idx])
                        or ego_reached_goal):
                    done = True
                    # Render final state without trajectory overlay
                    if self.config.viz:
                        if collision_info is not None:
                            # Build collision state from state_before, move both
                            # vehicles to their actual collision positions
                            import copy
                            final_state = copy.deepcopy(state_before)
                            active = final_state.get("active_agent_indices", [])
                            ents = final_state.get("entities", [])
                            if active and ego_agent_idx < len(active) and active[ego_agent_idx] < len(ents):
                                ego = ents[active[ego_agent_idx]]
                                ego["x"] = collision_info["ego_x"]
                                ego["y"] = collision_info["ego_y"]
                            oidx = collision_info.get("other_entity_idx", -1)
                            if 0 <= oidx < len(ents):
                                other = ents[oidx]
                                other["x"] = collision_info["other_x"]
                                other["y"] = collision_info["other_y"]
                        else:
                            final_state = state_after
                        self._render_step(
                            map_output_dir, step_idx, final_state, final_actions[ego_agent_idx],
                            None, axis_limits, map_idx, env_reward=real_reward,
                            collision_info=collision_info,
                            test_agent_idx=ego_agent_idx,
                            component_names=component_names,
                            step_components_raw=step_components_raw,
                            step_components_weighted=step_components_weighted,
                        )
                    # Extract metrics from env info
                    ego_info = None
                    if infos is not None and len(infos) > 0:
                        ego_info = infos[ego_agent_idx] if isinstance(infos, (list, np.ndarray)) and len(infos) > ego_agent_idx else infos
                    elif hasattr(env, 'get_agent_log'):
                        ego_info = env.get_agent_log(ego_agent_idx)
                    elif hasattr(env, 'get_episode_log'):
                        ego_info = env.get_episode_log()

                    if isinstance(ego_info, dict) and ego_info:
                        completion_rate = ego_info.get("completion_rate", -1)
                        metrics.goal_reached = completion_rate > 0 if completion_rate != -1 else False
                        metrics.collision_rate = ego_info.get("collision_rate", -1)
                        metrics.offroad_rate = ego_info.get("offroad_rate", -1)
                        # Store additional metrics
                        metrics.episode_return = ego_info.get("episode_return", -1)
                        metrics.score = ego_info.get("score", -1)
                        metrics.lane_alignment_rate = ego_info.get("lane_alignment_rate", -1)
                        # Derived [0, 1] benchmark scores (higher = better).
                        steps_alive = max(ego_info.get("lane_distance_count", 0.0), 1.0)
                        viol = ego_info.get("comfort_violations", 0.0)
                        aligned = ego_info.get("lane_aligned_steps", 0.0)
                        mean_dist = ego_info.get("lane_distance_avg", 0.0)  # already pre-averaged in binding
                        metrics.score_comfort  = max(0.0, 1.0 - min(viol / (3.0 * steps_alive), 1.0))
                        metrics.score_l_align  = max(0.0, min(aligned / steps_alive, 1.0))
                        metrics.score_l_center = max(0.0, 1.0 - min(mean_dist / 2.0, 1.0))

                    # Set at-fault collision rate (1.0 if any at-fault collision, 0.0 otherwise)
                    metrics.at_fault_collision_rate = 1.0 if at_fault_steps > 0 else 0.0
                    metrics.mean_speed_mps = ego_speed_sum / max(ego_speed_steps, 1)

                    # Set uncertainty metrics
                    if step_aleatoric:
                        metrics.mean_aleatoric = float(np.mean(step_aleatoric))
                    if step_epistemic:
                        metrics.mean_epistemic = float(np.mean(step_epistemic))
                    if step_value_variance:
                        metrics.mean_value_variance = float(np.mean(step_value_variance))

                    # Collect step-level data for per-step plots
                    if self.config.compute_uncertainty:
                        self._step_aleatoric_all.extend(step_aleatoric)
                        self._step_epistemic_all.extend(step_epistemic)
                        self._step_value_variance_all.extend(step_value_variance)
                        self._step_rewards_all.extend(step_rewards)


            # Hybrid planner diagnostics: save per-step CSV + timeline plot
            if hasattr(ego_planner, '_step_planners') and ego_planner._step_planners:
                os.makedirs(map_output_dir, exist_ok=True)
                self._save_hybrid_diagnostics(
                    map_output_dir, ego_planner, step_rewards, collision_step,
                    counterfactual_rewards,
                )

            # Create video
            if self.config.viz:
                video_path = os.path.join(map_output_dir, "episode.mp4")
                self._create_video(map_output_dir, video_path)

            # Cleanup. Prefer the planner's own close() (Hybrid handles its
            # PDM, PPO-rollout and lookahead batch envs internally); fall back
            # to the historical hard-coded paths for planners that predate it.
            if hasattr(ego_planner, 'close') and callable(ego_planner.close):
                ego_planner.close()
            else:
                if hasattr(ego_planner, 'batch_env'):
                    ego_planner.batch_env.close()
                if hasattr(ego_planner, 'pdm') and hasattr(ego_planner.pdm, 'batch_env'):
                    ego_planner.pdm.batch_env.close()
            ego_planner = None
            if other_planner is not None and hasattr(other_planner, 'close') and callable(other_planner.close):
                other_planner.close()
            other_planner = None
            env.close()
            env = None

            # Periodic lightweight GC sweep only (every 256 maps). Avoids ~75 ms
            # full-heap gc.collect() + CUDA allocator synchronize/flush on every map,
            # which previously added 97–180 s of pure overhead on 2,000-map evals.
            del planners
            if ensemble is not None:
                del ensemble
            if (map_idx + 1) % 256 == 0:
                import gc as _gc

                _gc.collect()

            # Set total evaluation time
            metrics.total_time_s = time.perf_counter() - map_start_time

            # Attach per-component reward breakdown (ego-only episode sums).
            if len(component_names) > 0:
                metrics.reward_components = {
                    name: float(component_totals[i])
                    for i, name in enumerate(component_names)
                }
                metrics.reward_components_raw = {
                    name: float(component_totals_raw[i])
                    for i, name in enumerate(component_names)
                }

            return metrics, collision_snapshots

        except Exception as e:
            log.exception("Error evaluating map %d (ID %d)", map_idx, map_id)
            return None, []
        finally:
            if ego_planner is not None:
                self._safe_close_planner(ego_planner)
                if not (hasattr(ego_planner, "close") and callable(ego_planner.close)):
                    if hasattr(ego_planner, "pdm") and hasattr(ego_planner.pdm, "batch_env"):
                        try:
                            ego_planner.pdm.batch_env.close()
                        except Exception:
                            log.exception("Error closing ego_planner.pdm.batch_env")
            if other_planner is not None:
                self._safe_close_planner(other_planner)
            if env is not None:
                try:
                    env.close()
                except Exception:
                    log.exception("Error closing Drive env in _evaluate_map cleanup")

    def _count_visible_agents(self, state: Dict) -> int:
        """Count agents that are visible (not removed, not at -10000)."""
        entities = state.get("entities", [])
        active_indices = state.get("active_agent_indices", [])
        visible = 0
        for idx in (active_indices or []):
            if idx < len(entities):
                e = entities[idx]
                removed = e.get("removed", 0)
                x = e.get("x", 0)
                if removed == 0 and x > -9000:
                    visible += 1
        return visible

    def _create_env(self, map_id: int, human_agent_idx: int = 0) -> Optional[Drive]:
        """Create environment for a map.

        Args:
            map_id: Map ID to load.
            human_agent_idx: Which agent in the scenario to treat as ego (default 0).
        """
        if map_id < 0:
            raise ValueError(f"map_id must be non-negative, got {map_id}")

        eval_ini = os.path.join(os.path.dirname(__file__), "..", "config", "evaluation.ini")
        env_kwargs = dict(
            use_all_maps=False,
            resample_frequency=910,
            episode_length=self.config.episode_length,
            action_type=self.config.action_type,
            dynamics_model=self.config.dynamics_model,
            reward_conditioning=self.config.reward_conditioning,
            creward_deterministic=self.config.creward_deterministic,
            # Pass the entity index (from manifest) directly so the C env can
            # dispatch creward_ego to the correct agent regardless of how
            # human_agent_idx is interpreted elsewhere.
            ego_entity_idx=human_agent_idx,
            creward_ego=self.config.creward_ego,
            creward_traffic=self.config.creward_traffic,
            max_controlled_agents=-1,
            goal_behavior=self.config.goal_behavior,
            goal_lane_change_prob=self.config.goal_lane_change_prob,
            goal_target_distance=self.config.goal_target_distance,
            collision_behavior=self.config.collision_behavior,
            offroad_behavior=self.config.offroad_behavior,
            termination_mode=self.config.termination_mode,
            map_id=map_id,
            split=self.config.split,
            goal_speed=100,
            goal_radius=2.0,
            human_agent_idx=human_agent_idx,
            control_mode="control_evaluation",
            num_agents=128,
            ini_file=eval_ini,
        )
        # Optional global env-reward overrides (e.g. velocity, timestep) come
        # from config.env_reward_overrides and are forwarded only when set.
        for k, v in (self.config.env_reward_overrides or {}).items():
            env_kwargs[k] = v
        # emit_jerk_ego_obs forwarded only when enabled (drive.py only accepts
        # it once the Python-side plumbing is completed; stripping on False
        # keeps all standard eval paths working).
        if getattr(self.config, "emit_jerk_ego_obs", False):
            env_kwargs["emit_jerk_ego_obs"] = True
        env = Drive(**env_kwargs)

        if env.num_envs == 0 or env.num_agents == 0:
            env.close()
            return None

        return env

    def _render_step(self, output_dir, step_idx, state, action0, planner, axis_limits, map_idx, env_reward=None, collision_info=None, traffic_planner=None, test_agent_idx=0, component_names=None, step_components_raw=None, step_components_weighted=None):
        """Render a single step."""
        viz_config = VizConfig()
        fig, ax = plt.subplots(figsize=(12, 12))

        plot_simulator_state(
            state,
            viz_config=viz_config.__dict__,
            test_agent_idx=test_agent_idx,
            ax=ax,
            axis_limits=axis_limits,
        )

        if planner is not None:
            planner.plot(ax, state, axis_limits=axis_limits)

        if traffic_planner is not None and hasattr(traffic_planner, 'plot'):
            traffic_planner.plot(ax, state, axis_limits=axis_limits)

        # Compute ego speed from state
        ego_speed = 0.0
        active_indices = state.get("active_agent_indices", [])
        entities = state.get("entities", [])
        if test_agent_idx < len(active_indices) and active_indices[test_agent_idx] < len(entities):
            ego = entities[active_indices[test_agent_idx]]
            vx = ego.get("vx", 0.0)
            vy = ego.get("vy", 0.0)
            ego_speed = (vx**2 + vy**2) ** 0.5

        title = f"Map {map_idx} | Step {step_idx + 1} | v={ego_speed:.1f} m/s | a=[{action0[0]:+.2f}, {action0[1]:+.2f}]"
        # Show active planner for hybrid planner
        if hasattr(planner, '_using_pdm'):
            active = "PDM" if planner._using_pdm else "PPO"
            mi = getattr(planner, 'last_epistemic', 0.0)
            title += f" | {active} (MI={mi:.3f})"
        # Show collision info (type + at-fault)
        if collision_info is not None:
            ctype = collision_info["type"]
            fault = collision_info["at_fault"]
            ctype_name = ctype.name if hasattr(ctype, 'name') else str(ctype)
            fault_str = "AT FAULT" if fault else "NO FAULT"
            title += f" | COLLISION: {ctype_name} ({fault_str})"
        ax.set_title(title, fontsize=14)

        # Add reward breakdown text box for all elite proposals
        reward_lines = []
        scores = getattr(planner, '_last_reward_scores', None) if planner is not None else None
        if scores is not None:
            elite_size = getattr(planner.config, 'elite_size', len(scores))
            n_elites = min(elite_size, len(scores))
            costs = planner._last_trajectory_costs
            # Columns: [0]goal_d [1]lane_d [2]speed [3]jerk [4]collision [5]offroad
            reward_lines.append("  #  rew   gd   ld  spd  jrk col ofr")
            for i in range(n_elites):
                s = scores[i]
                r = float(-costs[i]) if costs is not None else 0.0
                reward_lines.append(
                    f" {i:>2d} {r:.2f} {s[0]:.2f} {s[1]:.2f}  {s[2]:.0f}  {s[3]:.2f}  {s[4]:.0f}   {s[5]:.0f}"
                )
        if env_reward is not None:
            reward_lines.append(f"\nEnv reward: {env_reward:+.4f}")
        if component_names and step_components_raw is not None:
            reward_lines.append("Per-component (raw | weighted):")
            for i, name in enumerate(component_names):
                raw_v = float(step_components_raw[i])
                w_v = float(step_components_weighted[i]) if step_components_weighted is not None else 0.0
                reward_lines.append(f"  {name:<12s} {raw_v:+8.3f} | {w_v:+8.4f}")
        if reward_lines:
            text = "\n".join(reward_lines)
            ax.text(0.02, 0.98, text, transform=ax.transAxes, fontsize=6,
                    verticalalignment='top', fontfamily='monospace',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.85))

        fig.tight_layout()
        output_path = os.path.join(output_dir, f"step_{step_idx:03d}.png")
        fig.savefig(output_path, dpi=100)
        plt.close(fig)

    def _create_video(self, image_dir: str, output_path: str, fps: int = 10):
        """Create GIF from images."""
        pattern = os.path.join(image_dir, "step_*.png")
        image_files = sorted(globlib.glob(pattern))

        if not image_files:
            return

        gif_path = output_path.replace(".mp4", ".gif")

        try:
            frames = [Image.open(f) for f in image_files]
            duration = int(1000 / fps)
            frames[0].save(
                gif_path,
                save_all=True,
                append_images=frames[1:],
                duration=duration,
                loop=0,
            )
        except Exception:
            pass

    def _save_hybrid_summary(self):
        """Aggregate hybrid planner stats across all maps and save summary."""
        import json

        data = self._hybrid_map_data
        n_maps = len(data)
        total_switches = sum(d["num_switches"] for d in data)
        total_pdm = sum(d["pdm_steps"] for d in data)
        total_steps = sum(d["total_steps"] for d in data)
        collisions_total = sum(1 for d in data if d["had_collision"])
        collisions_near_switch = sum(1 for d in data if d["collision_near_switch"])

        ppo_rewards = [d["mean_reward_ppo"] for d in data if d["mean_reward_ppo"] != 0.0]
        pdm_rewards = [d["mean_reward_pdm"] for d in data if d["mean_reward_pdm"] != 0.0]

        summary = {
            "num_maps": n_maps,
            "total_switches": total_switches,
            "mean_switches_per_map": total_switches / n_maps if n_maps else 0,
            "pdm_step_fraction": total_pdm / total_steps if total_steps else 0,
            "mean_reward_ppo_steps": float(np.mean(ppo_rewards)) if ppo_rewards else None,
            "mean_reward_pdm_steps": float(np.mean(pdm_rewards)) if pdm_rewards else None,
            "collisions_total": collisions_total,
            "collisions_near_switch": collisions_near_switch,
            "collision_near_switch_rate": collisions_near_switch / collisions_total if collisions_total else 0,
            # Exclude raw step data from JSON (too large)
            "per_map": [
                {k: v for k, v in d.items() if not k.startswith("_")}
                for d in data
            ],
        }

        path = os.path.join(self.config.output_dir, "hybrid_summary.json")
        with open(path, "w") as f:
            json.dump(summary, f, indent=2)

        # Aggregate plot across all maps
        self._plot_hybrid_aggregate(data)
        self._plot_hybrid_uncertainty_correlation(data)

        log.info("-" * 60)
        log.info("HYBRID PLANNER DIAGNOSTICS")
        log.info("-" * 60)
        log.info("PDM usage:     %d/%d steps (%.1f%%)", total_pdm, total_steps,
                 100.0 * total_pdm / total_steps if total_steps else 0)
        log.info("Switches:      %d total (%.1f/map)", total_switches,
                 total_switches / n_maps if n_maps else 0)
        if ppo_rewards:
            log.info("Mean rew PPO:  %+.4f", float(np.mean(ppo_rewards)))
        if pdm_rewards:
            log.info("Mean rew PDM:  %+.4f", float(np.mean(pdm_rewards)))
        if collisions_total > 0:
            log.info("Collisions:    %d total, %d near switch (%.0f%%)",
                     collisions_total, collisions_near_switch,
                     100.0 * collisions_near_switch / collisions_total)
        log.info("Summary: %s", path)
        log.info("-" * 60)

    def _plot_hybrid_aggregate(self, data):
        """Create aggregate plots across all maps for hybrid planner analysis.

        2×2 figure:
        1. Re-switch frequency: how many additional switches within N steps?
        2. Switch count vs map outcome (reward), colored by collision
        3. Switch gap distribution + collision rate by gap size
        4. Counterfactual advantage by planner (violin plots)
        """
        output_dir = self.config.output_dir
        N_VALUES = [5, 10, 15, 20]

        # Collect all switch step indices per map (for re-switch analysis)
        all_switch_lists = []
        for d in data:
            if d["switch_steps"]:
                all_switch_lists.append((d["switch_steps"], d["total_steps"]))

        # --- Build 2×2 figure ---
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))

        total_switches = sum(d["num_switches"] for d in data)

        # ================================================================
        # Panel 1: Re-switch frequency within N steps (KEPT AS-IS)
        # ================================================================
        ax1 = axes[0, 0]

        if total_switches > 0:
            mean_reswitches = []
            for N in N_VALUES:
                reswitch_counts = []
                for switches, _ in all_switch_lists:
                    for i, s in enumerate(switches):
                        count = 0
                        for j in range(i + 1, len(switches)):
                            if switches[j] - s <= N:
                                count += 1
                            else:
                                break
                        reswitch_counts.append(count)
                mean_reswitches.append(
                    float(np.mean(reswitch_counts)) if reswitch_counts else 0.0
                )

            x_pos = np.arange(len(N_VALUES))
            bars = ax1.bar(
                x_pos, mean_reswitches,
                color=["#66bb6a", "#42a5f5", "#ab47bc", "#ef5350"],
                alpha=0.8, edgecolor="black", linewidth=0.8,
            )
            for bar, val in zip(bars, mean_reswitches):
                ax1.text(
                    bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=10, fontweight="bold",
                )
            ax1.set_xticks(x_pos)
            ax1.set_xticklabels([str(n) for n in N_VALUES])
            ax1.set_xlabel("Window size N (steps)")
            ax1.set_ylabel("Mean additional switches within N steps")
            ax1.set_title("Re-switch frequency after each switch")
            ax1.text(
                0.97, 0.97,
                f"Total switches: {total_switches}\n"
                f"Maps with switches: {len(all_switch_lists)}/{len(data)}",
                transform=ax1.transAxes, fontsize=9, verticalalignment="top",
                horizontalalignment="right", fontfamily="monospace",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85),
            )
        else:
            ax1.text(0.5, 0.5, "No switches occurred",
                     transform=ax1.transAxes, ha="center", va="center", fontsize=12)
            ax1.set_title("Re-switch frequency after each switch")

        # ================================================================
        # Panel 2: Switch count vs map outcome
        # ================================================================
        ax2 = axes[0, 1]

        switch_counts = []
        total_rewards = []
        had_collisions = []
        for d in data:
            switch_counts.append(d["num_switches"])
            total_rewards.append(sum(d["_step_rewards"]))
            had_collisions.append(d["had_collision"])

        switch_counts = np.array(switch_counts)
        total_rewards = np.array(total_rewards)
        had_collisions = np.array(had_collisions)

        # Scatter: no collision (green circles) then collision (red x)
        no_coll = ~had_collisions
        if no_coll.any():
            ax2.scatter(
                switch_counts[no_coll], total_rewards[no_coll],
                color="#4caf50", marker="o", alpha=0.4, s=18,
                label=f"No collision ({no_coll.sum()})", zorder=3,
            )
        if had_collisions.any():
            ax2.scatter(
                switch_counts[had_collisions], total_rewards[had_collisions],
                color="#ef5350", marker="x", alpha=0.6, s=25,
                label=f"Collision ({had_collisions.sum()})", zorder=4,
            )

        # Regression line
        if len(switch_counts) > 2 and switch_counts.std() > 0:
            coeffs = np.polyfit(switch_counts, total_rewards, 1)
            x_fit = np.linspace(switch_counts.min(), switch_counts.max(), 50)
            ax2.plot(x_fit, np.polyval(coeffs, x_fit), color="black",
                     linewidth=1.5, linestyle="--", alpha=0.7, zorder=5)
            corr = np.corrcoef(switch_counts, total_rewards)[0, 1]

            # Collision rate by switch count bucket
            buckets = [(0, 0), (1, 3), (4, 8), (9, 15), (16, 100)]
            bucket_labels = []
            bucket_coll_rates = []
            for lo, hi in buckets:
                mask = (switch_counts >= lo) & (switch_counts <= hi)
                if mask.sum() > 0:
                    bucket_labels.append(f"{lo}-{hi}" if lo != hi else str(lo))
                    bucket_coll_rates.append(had_collisions[mask].mean())

            coll_text = "Collision rate by #switches:\n"
            for lbl, rate in zip(bucket_labels, bucket_coll_rates):
                coll_text += f"  {lbl:>5s}: {rate:.0%}\n"

            ax2.text(
                0.03, 0.97,
                f"r = {corr:.3f}\n{coll_text}",
                transform=ax2.transAxes, fontsize=8, verticalalignment="top",
                fontfamily="monospace",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85),
            )

        ax2.axhline(y=0, color="gray", linestyle="-", linewidth=0.5)
        ax2.set_xlabel("Number of switches")
        ax2.set_ylabel("Total map reward")
        ax2.set_title("Switches vs map outcome")
        ax2.legend(fontsize=8, loc="upper right")

        # ================================================================
        # Panel 3: Switch gap distribution + collision rate by min gap
        # ================================================================
        ax3 = axes[1, 0]

        # Compute gaps between consecutive switches
        all_gaps = []
        per_map_min_gap = []  # (min_gap, had_collision) per map with ≥2 switches
        for d in data:
            sw = d["switch_steps"]
            if len(sw) >= 2:
                gaps = [sw[i+1] - sw[i] for i in range(len(sw) - 1)]
                all_gaps.extend(gaps)
                per_map_min_gap.append((min(gaps), d["had_collision"]))

        if all_gaps:
            # Histogram of gap sizes — build bins up to max gap
            max_gap = max(all_gaps)
            bin_edges = [1, 2, 3, 4, 5]
            bin_labels = ["1", "2", "3", "4"]
            if max_gap >= 5:
                bin_edges.append(10)
                bin_labels.append("5-9")
            if max_gap >= 10:
                bin_edges.append(20)
                bin_labels.append("10-19")
            if max_gap >= 20:
                bin_edges.append(max_gap + 1)
                bin_labels.append("20+")
            else:
                bin_edges[-1] = max_gap + 1  # extend last bin
            counts, _ = np.histogram(all_gaps, bins=bin_edges)

            x_pos = np.arange(len(bin_labels))
            ax3.bar(x_pos, counts, color="#42a5f5", alpha=0.7, edgecolor="black",
                    linewidth=0.8, label="Gap count")
            ax3.set_xticks(x_pos)
            ax3.set_xticklabels(bin_labels)
            ax3.set_xlabel("Gap between consecutive switches (steps)")
            ax3.set_ylabel("Count", color="#42a5f5")
            ax3.tick_params(axis="y", labelcolor="#42a5f5")

            # Overlay: collision rate for maps whose min gap falls in each bucket
            ax3b = ax3.twinx()
            if per_map_min_gap:
                min_gaps = np.array([g for g, _ in per_map_min_gap])
                min_colls = np.array([c for _, c in per_map_min_gap])
                coll_rates = []
                for i in range(len(bin_edges) - 1):
                    mask = (min_gaps >= bin_edges[i]) & (min_gaps < bin_edges[i+1])
                    if mask.sum() > 0:
                        coll_rates.append(min_colls[mask].mean())
                    else:
                        coll_rates.append(np.nan)
                coll_rates = np.array(coll_rates, dtype=float)
                valid = ~np.isnan(coll_rates)
                ax3b.plot(x_pos[valid], coll_rates[valid], color="#ef5350",
                          linewidth=2, marker="s", markersize=6, zorder=5,
                          label="Collision rate (min gap)")
                ax3b.set_ylabel("Collision rate", color="#ef5350")
                ax3b.tick_params(axis="y", labelcolor="#ef5350")
                ax3b.set_ylim(0, 1)
                ax3b.legend(fontsize=8, loc="upper right")

            # Annotate
            short_gap_pct = sum(1 for g in all_gaps if g <= 3) / len(all_gaps) * 100
            ax3.text(
                0.97, 0.55,
                f"Gaps ≤ 3 steps: {short_gap_pct:.0f}%\n"
                f"Total gaps: {len(all_gaps)}",
                transform=ax3.transAxes, fontsize=9, verticalalignment="top",
                horizontalalignment="right", fontfamily="monospace",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85),
            )
            ax3.set_title("Switch gap distribution + collision rate")
        else:
            ax3.text(0.5, 0.5, "Not enough switches for gap analysis",
                     transform=ax3.transAxes, ha="center", va="center", fontsize=12)
            ax3.set_title("Switch gap distribution")

        # ================================================================
        # Panel 4: Counterfactual advantage by planner (violin)
        # ================================================================
        ax4 = axes[1, 1]

        ppo_deltas = []  # CF_reward - chosen_reward when PPO was chosen
        pdm_deltas = []  # CF_reward - chosen_reward when PDM was chosen
        for d in data:
            cf_rewards = d.get("_step_cf_rewards", [])
            rewards = d["_step_rewards"]
            planners_list = d["_step_planners"]
            n = min(len(rewards), len(planners_list), len(cf_rewards))
            for i in range(n):
                cf_r = cf_rewards[i]
                if cf_r is None:
                    continue
                delta = cf_r - rewards[i]
                if planners_list[i] == "PPO":
                    ppo_deltas.append(delta)
                else:
                    pdm_deltas.append(delta)

        if ppo_deltas or pdm_deltas:
            violin_data = []
            violin_positions = []
            violin_labels = []

            if ppo_deltas:
                violin_data.append(ppo_deltas)
                violin_positions.append(0)
                violin_labels.append(f"PPO chosen\n(n={len(ppo_deltas)})")
            if pdm_deltas:
                violin_data.append(pdm_deltas)
                violin_positions.append(1)
                violin_labels.append(f"PDM chosen\n(n={len(pdm_deltas)})")

            parts = ax4.violinplot(
                violin_data, positions=violin_positions,
                showmeans=True, showmedians=True, showextrema=False,
            )
            colors = ["#4caf50", "#2196f3"]
            for i, body in enumerate(parts["bodies"]):
                body.set_facecolor(colors[i] if i < len(colors) else "#999")
                body.set_alpha(0.6)
            parts["cmeans"].set_color("black")
            parts["cmedians"].set_color("orange")

            ax4.axhline(y=0, color="gray", linestyle="-", linewidth=1)
            ax4.set_xticks(violin_positions)
            ax4.set_xticklabels(violin_labels, fontsize=9)
            ax4.set_ylabel("Counterfactual advantage\n(CF reward - chosen reward)")
            ax4.set_title("Would the other planner have been better?")

            # Annotations
            texts = []
            if ppo_deltas:
                ppo_arr = np.array(ppo_deltas)
                ppo_better_pct = (ppo_arr < 0).mean() * 100  # negative = PPO was better
                texts.append(
                    f"PPO chosen:\n"
                    f"  mean adv: {ppo_arr.mean():+.4f}\n"
                    f"  PDM better: {(ppo_arr > 0).sum()}/{len(ppo_arr)} ({(ppo_arr > 0).mean()*100:.0f}%)"
                )
            if pdm_deltas:
                pdm_arr = np.array(pdm_deltas)
                texts.append(
                    f"PDM chosen:\n"
                    f"  mean adv: {pdm_arr.mean():+.4f}\n"
                    f"  PPO better: {(pdm_arr > 0).sum()}/{len(pdm_arr)} ({(pdm_arr > 0).mean()*100:.0f}%)"
                )
            ax4.text(
                0.03, 0.97, "\n".join(texts),
                transform=ax4.transAxes, fontsize=8, verticalalignment="top",
                fontfamily="monospace",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85),
            )
        else:
            ax4.text(0.5, 0.5, "No counterfactual data",
                     transform=ax4.transAxes, ha="center", va="center", fontsize=12)
            ax4.set_title("Counterfactual advantage")

        fig.suptitle(
            f"Hybrid Planner Aggregate  |  {len(data)} maps  |  "
            f"{total_switches} switches  |  "
            f"{sum(1 for d in data if d['had_collision'])} collisions",
            fontsize=13, fontweight="bold",
        )
        fig.tight_layout()
        plot_path = os.path.join(output_dir, "hybrid_aggregate.png")
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        log.info("Aggregate plot: %s", plot_path)

    def _plot_hybrid_uncertainty_correlation(self, data):
        """Create uncertainty/value-variance vs reward correlation plots.

        1×3 figure:
        1. Aleatoric uncertainty vs per-step reward
        2. Epistemic uncertainty vs per-step reward
        3. Value prediction variance vs per-step reward
        """
        output_dir = self.config.output_dir

        # Collect all per-step data across maps
        all_aleatorics = []
        all_epistemics = []
        all_value_vars = []
        all_rewards = []
        all_planners = []

        for d in data:
            rewards = d.get("_step_rewards", [])
            aleatorics = d.get("_step_aleatorics", [])
            epistemics = d.get("_step_epistemics", [])
            value_vars = d.get("_step_value_vars", [])
            planners = d.get("_step_planners", [])
            n = min(len(rewards), len(epistemics))
            if not aleatorics or not value_vars:
                continue
            n = min(n, len(aleatorics), len(value_vars))
            for i in range(n):
                all_rewards.append(rewards[i])
                all_aleatorics.append(aleatorics[i])
                all_epistemics.append(epistemics[i])
                all_value_vars.append(value_vars[i])
                all_planners.append(planners[i] if i < len(planners) else "PPO")

        if not all_rewards:
            return

        rewards = np.array(all_rewards)
        aleatorics = np.array(all_aleatorics)
        epistemics = np.array(all_epistemics)
        value_vars = np.array(all_value_vars)
        is_ppo = np.array([p == "PPO" for p in all_planners])

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        for ax, unc, label in [
            (axes[0], aleatorics, "Aleatoric Uncertainty (entropy)"),
            (axes[1], epistemics, "Epistemic Uncertainty (MI)"),
            (axes[2], value_vars, "Value Prediction Variance"),
        ]:
            # Subsample for readability
            n_pts = len(rewards)
            if n_pts > 5000:
                idx = np.random.default_rng(42).choice(n_pts, 5000, replace=False)
            else:
                idx = np.arange(n_pts)

            # Scatter colored by planner
            ppo_mask = is_ppo[idx]
            pdm_mask = ~ppo_mask
            ax.scatter(unc[idx[ppo_mask]], rewards[idx[ppo_mask]],
                       alpha=0.25, s=10, c="#2ecc71", label="PPO", rasterized=True)
            ax.scatter(unc[idx[pdm_mask]], rewards[idx[pdm_mask]],
                       alpha=0.25, s=10, c="#3498db", label="PDM", rasterized=True)

            # Trend line + correlation (on full data)
            if len(rewards) > 2 and np.std(unc) > 1e-10:
                corr = np.corrcoef(unc, rewards)[0, 1]
                z = np.polyfit(unc, rewards, 1)
                p = np.poly1d(z)
                x_range = np.linspace(unc.min(), unc.max(), 100)
                ax.plot(x_range, p(x_range), "r--", alpha=0.8, linewidth=2)
                ax.set_title(f"{label}\nr = {corr:.3f}  (n={len(rewards)})", fontsize=10)
            else:
                ax.set_title(label, fontsize=10)

            ax.set_xlabel(label.split("(")[0].strip(), fontsize=9)
            ax.set_ylabel("Per-step Reward", fontsize=9)
            ax.legend(fontsize=8, loc="best", markerscale=2)

        fig.suptitle("Hybrid Planner: Uncertainty vs Reward Correlation", fontsize=13, fontweight="bold")
        fig.tight_layout()
        plot_path = os.path.join(output_dir, "hybrid_uncertainty_correlation.png")
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        log.info("Uncertainty correlation plot: %s", plot_path)

    def _save_hybrid_diagnostics(self, output_dir, planner, step_rewards,
                                 collision_step, counterfactual_rewards=None):
        """Save per-step CSV and timeline plot for hybrid planner."""
        import csv as _csv

        planners = planner._step_planners
        epistemics = planner._step_epistemics
        threshold = planner.threshold
        self._hybrid_threshold = threshold  # Store for aggregate plot
        n = len(planners)
        has_cf = counterfactual_rewards and any(r is not None for r in counterfactual_rewards)

        # Per-step CSV
        csv_path = os.path.join(output_dir, "hybrid_steps.csv")
        cumulative = 0.0
        header = ["step", "planner", "epistemic", "reward", "cumulative_reward"]
        if has_cf:
            header.append("counterfactual_reward")
        with open(csv_path, "w", newline="") as f:
            w = _csv.writer(f)
            w.writerow(header)
            for i in range(n):
                r = step_rewards[i] if i < len(step_rewards) else 0.0
                cumulative += r
                row = [i, planners[i], f"{epistemics[i]:.4f}", f"{r:.4f}", f"{cumulative:.4f}"]
                if has_cf:
                    cf_r = counterfactual_rewards[i] if i < len(counterfactual_rewards) and counterfactual_rewards[i] is not None else ""
                    row.append(f"{cf_r:.4f}" if isinstance(cf_r, float) else cf_r)
                w.writerow(row)

        # Collect aggregate data for this map
        switch_steps = []
        for i in range(1, n):
            if planners[i] != planners[i - 1]:
                switch_steps.append(i)

        ppo_rewards = [step_rewards[i] for i in range(min(n, len(step_rewards))) if planners[i] == "PPO"]
        pdm_rewards = [step_rewards[i] for i in range(min(n, len(step_rewards))) if planners[i] == "PDM"]

        collision_near_switch = False
        if collision_step is not None:
            for s in switch_steps:
                if abs(collision_step - s) <= 5:
                    collision_near_switch = True
                    break

        # Build CF rewards list (None → 0.0 for storage)
        cf_list = []
        if has_cf:
            cf_list = [
                counterfactual_rewards[i] if i < len(counterfactual_rewards) and counterfactual_rewards[i] is not None else 0.0
                for i in range(n)
            ]

        self._hybrid_map_data.append({
            "map_dir": output_dir,
            "total_steps": n,
            "pdm_steps": sum(1 for p in planners if p == "PDM"),
            "num_switches": len(switch_steps),
            "switch_steps": switch_steps,
            "mean_reward_ppo": float(np.mean(ppo_rewards)) if ppo_rewards else 0.0,
            "mean_reward_pdm": float(np.mean(pdm_rewards)) if pdm_rewards else 0.0,
            "had_collision": collision_step is not None,
            "collision_step": collision_step,
            "collision_near_switch": collision_near_switch,
            # Raw per-step data for aggregate analysis
            "_step_planners": list(planners),
            "_step_rewards": list(step_rewards[:n]),
            "_step_epistemics": list(epistemics[:n]),
            "_step_aleatorics": list(planner._step_aleatorics[:n]),
            "_step_value_vars": list(planner._step_value_vars[:n]),
            "_step_cf_rewards": cf_list,
        })

        # Timeline plot
        self._plot_hybrid_timeline(
            output_dir, planners, epistemics, step_rewards, threshold, collision_step,
        )

    def _plot_hybrid_timeline(self, output_dir, step_planners, step_epistemics,
                               step_rewards, threshold, collision_step):
        """Generate a two-panel timeline plot for hybrid planner diagnostics."""
        n = len(step_planners)
        if n == 0:
            return

        steps = np.arange(n)
        epistemics = np.array(step_epistemics[:n])
        rewards = np.array(step_rewards[:n]) if len(step_rewards) >= n else np.zeros(n)
        cum_rewards = np.cumsum(rewards)

        # Detect switch points
        switch_steps = []
        for i in range(1, n):
            if step_planners[i] != step_planners[i - 1]:
                switch_steps.append(i)

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 6), sharex=True)

        # Helper: shade background by active planner
        def shade_planner_regions(ax):
            i = 0
            while i < n:
                j = i + 1
                while j < n and step_planners[j] == step_planners[i]:
                    j += 1
                color = "#d4edda" if step_planners[i] == "PPO" else "#cce5ff"
                ax.axvspan(i - 0.5, j - 0.5, alpha=0.3, color=color, linewidth=0)
                i = j

        # Top panel: Epistemic uncertainty
        shade_planner_regions(ax1)
        ax1.plot(steps, epistemics, color="black", linewidth=1.2, label="Epistemic (MI)")
        ax1.axhline(y=threshold, color="orange", linestyle="--", linewidth=1.0,
                     label=f"Threshold ({threshold:.2f})")
        for s in switch_steps:
            ax1.axvline(x=s, color="gray", linestyle=":", linewidth=0.8, alpha=0.7)
        if collision_step is not None and collision_step < n:
            ax1.axvline(x=collision_step, color="red", linewidth=1.5, label="Collision")
        ax1.set_ylabel("Epistemic Uncertainty")
        ax1.legend(loc="upper right", fontsize=8)
        ax1.set_xlim(-0.5, n - 0.5)

        # Bottom panel: Cumulative reward
        shade_planner_regions(ax2)
        ax2.plot(steps, cum_rewards, color="black", linewidth=1.2, label="Cumulative Reward")
        for s in switch_steps:
            ax2.axvline(x=s, color="gray", linestyle=":", linewidth=0.8, alpha=0.7)
        if collision_step is not None and collision_step < n:
            ax2.axvline(x=collision_step, color="red", linewidth=1.5)
        ax2.set_ylabel("Cumulative Reward")
        ax2.set_xlabel("Step")
        ax2.set_xlim(-0.5, n - 0.5)

        # Legend for planner colors (shared)
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor="#d4edda", alpha=0.5, label="PPO"),
            Patch(facecolor="#cce5ff", alpha=0.5, label="PDM"),
        ]
        ax2.legend(handles=legend_elements, loc="upper right", fontsize=8)

        fig.suptitle(
            f"Hybrid Planner Timeline  |  {sum(1 for p in step_planners if p == 'PDM')}/{n} PDM steps  |  {len(switch_steps)} switches",
            fontsize=12,
        )
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, "hybrid_timeline.png"), dpi=120)
        plt.close(fig)

    def _reset_dashboard_accumulators(self):
        self._dash_n = 0
        self._dash_coll_sum = 0.0
        self._dash_coll_cnt = 0
        self._dash_offr_sum = 0.0
        self._dash_offr_cnt = 0
        self._dash_fault_sum = 0.0
        self._dash_fault_cnt = 0
        self._dash_lane_sum = 0.0
        self._dash_lane_cnt = 0
        self._dash_goal_reached = 0
        self._dash_map_time_sum = 0.0
        self._dash_reward = _RunningScalarStats()
        self._dash_goal_dist = _RunningScalarStats()
        self._dash_plan_time = _RunningScalarStats()

    def _accumulate_dashboard_metric(self, m: MapMetrics):
        if m.collision_rate >= 0:
            self._dash_coll_sum += m.collision_rate
            self._dash_coll_cnt += 1
        if m.offroad_rate >= 0:
            self._dash_offr_sum += m.offroad_rate
            self._dash_offr_cnt += 1
        if m.at_fault_collision_rate >= 0:
            self._dash_fault_sum += m.at_fault_collision_rate
            self._dash_fault_cnt += 1
        if m.lane_alignment_rate > 0:
            self._dash_lane_sum += m.lane_alignment_rate
            self._dash_lane_cnt += 1
        if m.goal_reached:
            self._dash_goal_reached += 1
        self._dash_map_time_sum += m.total_time_s
        self._dash_reward.add(m.total_reward)
        if m.final_goal_distance < float("inf"):
            self._dash_goal_dist.add(m.final_goal_distance)
        if m.num_steps > 0:
            self._dash_plan_time.add(m.avg_planning_time_ms)
        self._dash_n += 1

    def _compute_dashboard_stats(self):
        """Compute aggregated stats for the dashboard in O(1) incremental time."""
        metrics = self.all_metrics
        n = len(metrics)
        if n == 0:
            return None
        elapsed = time.perf_counter() - self._start_time

        if n == self._dash_n + 1:
            self._accumulate_dashboard_metric(metrics[-1])
        elif n != self._dash_n:
            self._reset_dashboard_accumulators()
            for m in metrics:
                self._accumulate_dashboard_metric(m)

        return {
            "n": n,
            "total_maps": self._total_maps,
            "elapsed": elapsed,
            "goal_reached": self._dash_goal_reached,
            "avg_coll": (self._dash_coll_sum / self._dash_coll_cnt) * 100.0 if self._dash_coll_cnt else 0,
            "avg_offr": (self._dash_offr_sum / self._dash_offr_cnt) * 100.0 if self._dash_offr_cnt else 0,
            "avg_fault": (self._dash_fault_sum / self._dash_fault_cnt) * 100.0 if self._dash_fault_cnt else 0,
            "avg_lane": (self._dash_lane_sum / self._dash_lane_cnt) * 100.0 if self._dash_lane_cnt else 0,
            "reward": self._dash_reward.to_dict(),
            "goal_dist": self._dash_goal_dist.to_dict(),
            "plan_time": self._dash_plan_time.to_dict(),
            "avg_map_time": self._dash_map_time_sum / n if n else 0,
            "maps_per_min": n / elapsed * 60 if elapsed > 0 else 0,
            "last": metrics[-1],
        }

    def _log_dashboard(self, stats):
        """Write plain-text dashboard to eval.log."""
        if stats is None or not log.isEnabledFor(logging.INFO):
            return
        n = stats["n"]
        r = stats["reward"]
        gd = stats["goal_dist"]
        pt = stats["plan_time"]
        last = stats["last"]
        elapsed = stats["elapsed"]

        eta_str = ""
        if n < stats["total_maps"]:
            eta = elapsed / n * (stats["total_maps"] - n)
            eta_str = f"  ETA: {int(eta)//60}m {int(eta)%60}s"
        else:
            eta_str = "  Done"

        em, es = int(elapsed) // 60, int(elapsed) % 60
        goal_icon = "+" if last.goal_reached else "-"
        coll_icon = "!" if last.collision_rate > 0 else " "

        log.info("--- %d/%d maps | %dm%ds%s ---", n, stats["total_maps"], em, es, eta_str)
        log.info("  Goal: %d/%d | Coll: %.1f%% | Fault: %.1f%% | Offroad: %.1f%% | Lane: %.1f%%",
                 stats["goal_reached"], n, stats["avg_coll"], stats["avg_fault"],
                 stats["avg_offr"], stats["avg_lane"])
        log.info("  Reward: %+.2f +/- %.2f | GoalDist: %.1fm | Plan: %.0fms | Map: %.1fs | %.1f maps/min",
                 r["mean"], r["std"], gd["mean"], pt["mean"],
                 stats["avg_map_time"], stats["maps_per_min"])
        log.info("  [%s%s] Map %d (ID=%d)  r=%+.2f  gd=%.1fm  t=%.1fs",
                 goal_icon, coll_icon, n - 1, last.map_id,
                 last.total_reward, last.final_goal_distance, last.total_time_s)
        if last.reward_components:
            # Always show all components so the user can see which ones are
            # effectively zero vs small-but-nonzero. Split across two lines to
            # keep the dashboard readable (6 + 5).
            items = list(last.reward_components.items())
            def _fmt(v):
                return f"{v:+.1e}" if (v != 0.0 and abs(v) < 0.01) else f"{v:+.4f}"
            parts = [f"{k}={_fmt(v)}" for k, v in items]
            log.info("          rewards: %s", "  ".join(parts[:6]))
            if len(parts) > 6:
                log.info("                   %s", "  ".join(parts[6:]))
        if last.reward_components_raw:
            # Behavior metrics (α-less, episode-summed). Same layout.
            items_raw = list(last.reward_components_raw.items())
            def _fmt_raw(v):
                return f"{v:+.1e}" if (v != 0.0 and abs(v) < 0.01) else f"{v:+.4f}"
            parts_raw = [f"{k}={_fmt_raw(v)}" for k, v in items_raw]
            log.info("          raw:     %s", "  ".join(parts_raw[:6]))
            if len(parts_raw) > 6:
                log.info("                   %s", "  ".join(parts_raw[6:]))

    def _print_dashboard(self, c1="[cyan]", c2="[white]", b1="[bright_cyan]", b2="[bright_white]", force: bool = False):
        """Print a rich dashboard to terminal and log plain-text version to eval.log."""
        stats = self._compute_dashboard_stats()

        # Log plain-text to eval.log on every map
        self._log_dashboard(stats)

        if not force and not self._console.is_terminal:
            return

        now = time.perf_counter()
        if not force and self._last_dashboard_render > 0.0 and (now - self._last_dashboard_render) < 1.0:
            return
        self._last_dashboard_render = now

        metrics = self.all_metrics
        n = len(metrics)
        elapsed = time.perf_counter() - self._start_time

        dashboard = Table(box=rich.box.ROUNDED, expand=True, show_header=False, border_style="bright_cyan")

        # Header row
        header = Table(box=None, expand=True, show_header=False)
        header.add_column(justify="left", width=40)
        header.add_column(justify="right", width=40)
        remaining = ""
        if n > 0 and self._total_maps > n:
            eta = elapsed / n * (self._total_maps - n)
            m, s = int(eta) // 60, int(eta) % 60
            remaining = f"{c1}ETA: {b2}{m}{c2}m {b2}{s}{c2}s"
        elif n >= self._total_maps:
            remaining = f"{b2}Done"
        h, rm = int(elapsed) // 3600, int(elapsed) % 3600
        m, s = rm // 60, rm % 60
        uptime = f"{b2}{h}{c2}h {b2}{m}{c2}m {b2}{s}{c2}s" if h else f"{b2}{m}{c2}m {b2}{s}{c2}s"
        header.add_row(
            f"{b1}PufferDrive Eval {b2}{n}{c2}/{b2}{self._total_maps} {c2}maps",
            f"{c1}Elapsed: {uptime}  {remaining}",
        )
        dashboard.add_row(header)

        if stats is None:
            dashboard.add_row(f"{c2}  No maps evaluated yet")
            with self._console.capture() as capture:
                self._console.print(dashboard)
            print("\033[0;0H\033[J" + capture.get())
            return

        # Left: Summary stats
        left = Table(box=None, expand=True)
        left.add_column(f"{c1}Metric", justify="left", width=20)
        left.add_column(f"{c1}Value", justify="right", width=20)

        left.add_row(f"{c2}Goal Reached", f"{b2}{stats['goal_reached']}{c2}/{b2}{n}")
        left.add_row(f"{c2}Collision Rate", f"{b2}{stats['avg_coll']:.1f}{c2}%")
        left.add_row(f"{c2}At-Fault Coll.", f"{b2}{stats['avg_fault']:.1f}{c2}%")
        left.add_row(f"{c2}Offroad Rate", f"{b2}{stats['avg_offr']:.1f}{c2}%")
        left.add_row(f"{c2}Lane Alignment", f"{b2}{stats['avg_lane']:.1f}{c2}%")

        # Right: Performance stats
        r = stats["reward"]
        gd = stats["goal_dist"]
        pt = stats["plan_time"]
        right = Table(box=None, expand=True)
        right.add_column(f"{c1}Metric", justify="left", width=20)
        right.add_column(f"{c1}Value", justify="right", width=20)

        right.add_row(f"{c2}Reward", f"{b2}{r['mean']:+.2f} {c2}+/- {b2}{r['std']:.2f}")
        right.add_row(f"{c2}Goal Distance", f"{b2}{gd['mean']:.1f}{c2}m +/- {b2}{gd['std']:.1f}{c2}m")
        right.add_row(f"{c2}Plan Time", f"{b2}{pt['mean']:.0f}{c2}ms +/- {b2}{pt['std']:.0f}{c2}ms")
        right.add_row(f"{c2}Map Time", f"{b2}{stats['avg_map_time']:.1f}{c2}s")
        right.add_row(f"{c2}Throughput", f"{b2}{stats['maps_per_min']:.1f} {c2}maps/min")

        monitor = Table(box=None, expand=True, pad_edge=False)
        monitor.add_row(left, right)
        dashboard.add_row(monitor)

        # Last map row
        last = stats["last"]
        last_icon = "[green]+[/green]" if last.goal_reached else "[red]-[/red]"
        coll_icon = "[red]![/red]" if last.collision_rate > 0 else " "
        last_row = (
            f"  {last_icon}{coll_icon} Map {n-1} (ID={last.map_id})  "
            f"r={b2}{last.total_reward:+.2f}{c2}  "
            f"gd={b2}{last.final_goal_distance:.1f}{c2}m  "
            f"t={b2}{last.total_time_s:.1f}{c2}s"
        )
        dashboard.add_row(last_row)

        with self._console.capture() as capture:
            self._console.print(dashboard)
        print("\033[0;0H\033[J" + capture.get())

    def _log_summary(self, summary: Dict, total_time: float):
        """Log summary statistics."""
        r = summary["reward"]
        gd = summary["goal_distance"]
        pt = summary["planning_time_ms"]
        mt = summary["map_time_s"]
        cr = summary["collision_rate"]
        afcr = summary["at_fault_collision_rate"]
        orr = summary["offroad_rate"]

        log.info("=" * 60)
        log.info("RESULTS  (%d maps, %.1fs)", summary["num_maps"], total_time)
        log.info("-" * 60)
        log.info("Reward:      %+.2f +/- %.2f  (min=%+.2f, max=%+.2f)", r["mean"], r["std"], r["min"], r["max"])
        log.info("Goal dist:   %.1f +/- %.1fm  (min=%.1fm)", gd["mean"], gd["std"], gd["min"])
        log.info("Goal:        %d/%d reached", summary["goal_reached_count"], summary["num_maps"])
        log.info("Collision:   %.1f%%", cr * 100 if cr >= 0 else -1)
        log.info("At-fault:    %.1f%%", afcr * 100 if afcr >= 0 else -1)
        log.info("Offroad:     %.1f%%", orr * 100 if orr >= 0 else -1)
        log.info("Plan time:   %.1f +/- %.1f ms/step", pt["mean"], pt["std"])
        log.info("Map time:    %.1f +/- %.1fs", mt["mean"], mt["std"])
        log.info("=" * 60)
