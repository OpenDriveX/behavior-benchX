# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""SMART prediction model as a planner.

Uses the SMART trajectory prediction model to predict future positions
for all agents, then converts predictions to (acceleration, steering)
actions via a proportional controller.

Can be used as ego planner or traffic agent controller.
"""

import logging
import math
import os
import stat
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
import torch

from pufferlib.planning.base import BasePlanner
from pufferlib.prediction.binary_reader import read_binary_scenario
from pufferlib.prediction.map_tokenizer import load_map_codebook, tokenize_roads
from pufferlib.prediction.smart.graph_data import Batch, HeteroData, NodeStore
from pufferlib.prediction.smart.prediction_model import PredictionModel
from pufferlib.prediction.trajectory_tokenizer import (
    _get_codebook_blas_views,
    compute_token_data,
    load_motion_codebook,
)


log = logging.getLogger(__name__)
_ORIG_BATCH = Batch
_EMPTY_CENTER_F32 = torch.empty((0, 2), dtype=torch.float32)

_SMART_CL_CPP_PROBED = False
_SMART_CL_CPP_OPS = (None, None, None, None, None, None)
_SMART_CL_FUSED_PROBED = False
_SMART_CL_FUSED_OPS = (None, None)
_SMART_CL_WORKER_CAPS: dict[int, int] = {}
_SMART_MAP_CACHE: OrderedDict = OrderedDict()
_SMART_MAP_CACHE_MAX = 2048


def _get_smart_cl_cpp_ops():
    """Return tuple of C++ closed-loop SMART ops (or Nones when unavailable)."""
    global _SMART_CL_CPP_PROBED, _SMART_CL_CPP_OPS
    if not _SMART_CL_CPP_PROBED:
        _SMART_CL_CPP_PROBED = True
        try:
            import pufferlib._C  # noqa: F401

            _SMART_CL_CPP_OPS = (
                getattr(torch.ops.pufferlib, "smart_load_closed_loop_maps_stage1_cpu", None),
                getattr(torch.ops.pufferlib, "smart_build_closed_loop_stage1_cpu", None),
                getattr(torch.ops.pufferlib, "smart_build_closed_loop_finalize_cpu", None),
                getattr(torch.ops.pufferlib, "smart_center_map_batch_cpu", None),
                getattr(torch.ops.pufferlib, "match_map_tokens_local_mt_cpu", None),
                getattr(torch.ops.pufferlib, "match_tokens_multi_type_step_update_mt_cpu", None),
            )
        except (ImportError, AttributeError):
            _SMART_CL_CPP_OPS = (None, None, None, None, None, None)
    return _SMART_CL_CPP_OPS


def _get_smart_cl_fused_ops():
    """Return fused C++ closed-loop SMART ops (respects ``_SMART_CL_CPP_OPS`` disablement)."""
    global _SMART_CL_FUSED_PROBED, _SMART_CL_FUSED_OPS
    if _get_smart_cl_cpp_ops()[1] is None:
        return (None, None)
    if not _SMART_CL_FUSED_PROBED:
        _SMART_CL_FUSED_PROBED = True
        try:
            import pufferlib._C  # noqa: F401

            _SMART_CL_FUSED_OPS = (
                getattr(torch.ops.pufferlib, "smart_build_closed_loop_fused_cpu", None),
                getattr(torch.ops.pufferlib, "smart_gather_map_slab_cpu", None),
            )
        except (ImportError, AttributeError):
            _SMART_CL_FUSED_OPS = (None, None)
    return _SMART_CL_FUSED_OPS


def _pack_master_map_slab(planners) -> dict:
    """Concatenate all static map token tensors once into one master slab indexed by slot."""
    n = len(planners)
    pt_counts_list = [
        int(p.map_data["pt_token"]["num_nodes"]) if (p is not None and p.map_data is not None) else 0
        for p in planners
    ]
    pt_counts = torch.tensor(pt_counts_list, dtype=torch.int64)
    pt_ptr = torch.zeros(n + 1, dtype=torch.int64)
    if n > 0:
        torch.cumsum(pt_counts, dim=0, out=pt_ptr[1:])
    valid_p = [p for p, c in zip(planners, pt_counts_list) if c > 0]
    if not valid_p:
        return {
            "src_pos": torch.empty((0, 3), dtype=torch.float32),
            "src_traj": torch.empty((0, 3, 2), dtype=torch.float32),
            "orientation": torch.empty((0,), dtype=torch.float32),
            "token_idx": torch.empty((0,), dtype=torch.int64),
            "type": torch.empty((0,), dtype=torch.int64),
            "pl_type": torch.empty((0,), dtype=torch.int64),
            "side": torch.empty((0,), dtype=torch.int64),
            "pt_valid_mask": torch.empty((0,), dtype=torch.bool),
            "pt_pred_mask": torch.empty((0,), dtype=torch.bool),
            "pt_target_mask": torch.empty((0,), dtype=torch.bool),
            "polygon_idx": torch.empty((0,), dtype=torch.int64),
            "pt_counts": pt_counts,
            "pt_counts_list": pt_counts_list,
            "pt_ptr": pt_ptr,
        }
    pt_list = [p.map_data["pt_token"] for p in valid_p]
    return {
        "src_pos": torch.cat([pt["position"] for pt in pt_list], dim=0).contiguous(),
        "src_traj": torch.cat([p.map_data["map_save"]["traj_pos"] for p in valid_p], dim=0).contiguous(),
        "orientation": torch.cat([pt["orientation"] for pt in pt_list], dim=0).contiguous(),
        "token_idx": torch.cat([pt["token_idx"] for pt in pt_list], dim=0).contiguous(),
        "type": torch.cat([pt["type"] for pt in pt_list], dim=0).contiguous(),
        "pl_type": torch.cat([pt["pl_type"] for pt in pt_list], dim=0).contiguous(),
        "side": torch.cat([pt["side"] for pt in pt_list], dim=0).contiguous(),
        "pt_valid_mask": torch.cat([pt["pt_valid_mask"] for pt in pt_list], dim=0).contiguous(),
        "pt_pred_mask": torch.cat([pt["pt_pred_mask"] for pt in pt_list], dim=0).contiguous(),
        "pt_target_mask": torch.cat([pt["pt_target_mask"] for pt in pt_list], dim=0).contiguous(),
        "polygon_idx": torch.cat([p.map_data["token2pl_edge_index"][1] for p in valid_p], dim=0).contiguous(),
        "pt_counts": pt_counts,
        "pt_counts_list": pt_counts_list,
        "pt_ptr": pt_ptr,
    }


def _get_smart_cl_workers(n_items: int, max_workers: int = 16, items_per_worker: int = 1) -> int:
    if n_items <= 1:
        return 1
    ipw = max(1, int(items_per_worker))
    work_units = (int(n_items) + ipw - 1) // ipw
    if work_units <= 1:
        return 1
    cap = _SMART_CL_WORKER_CAPS.get(max_workers)
    if cap is None:
        try:
            from pufferlib.hardware import conservative_cpu_workers

            cap = conservative_cpu_workers(max_workers=max_workers)
        except Exception:
            cap = min(max_workers, os.cpu_count() or 1)
        _SMART_CL_WORKER_CAPS[max_workers] = cap
    return max(1, min(cap, work_units))


def _resolve_motion_handles(motion_codebook_data: dict) -> tuple[int, int, int]:
    """Return live C++ KD-tree handles (h_veh, h_ped, h_cyc) for motion codebook data."""
    cb_map = motion_codebook_data.get("_ro_token", motion_codebook_data["token"])
    _, _, _, _, _, h_veh = _get_codebook_blas_views(cb_map["veh"], ensure_live=True)
    _, _, _, _, _, h_ped = _get_codebook_blas_views(cb_map["ped"], ensure_live=True)
    _, _, _, _, _, h_cyc = _get_codebook_blas_views(cb_map["cyc"], ensure_live=True)
    handles = (int(h_veh), int(h_ped), int(h_cyc))
    if all(h > 0 for h in handles):
        motion_codebook_data["_motion_handles"] = handles
    return handles


class _CompactScenarioObjects:
    """Lazy sequence view over C++-loaded compact GT history tensors (zero dict creation unless indexed)."""

    __slots__ = ("ox", "oy", "oh", "ov", "ow", "ol", "_n")

    def __init__(self, ox: np.ndarray, oy: np.ndarray, oh: np.ndarray, ov: np.ndarray, ow: np.ndarray, ol: np.ndarray):
        self.ox = ox
        self.oy = oy
        self.oh = oh
        self.ov = ov
        self.ow = ow
        self.ol = ol
        self._n = int(ox.shape[0])

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, idx: int) -> dict:
        return {
            "traj_x": self.ox[idx],
            "traj_y": self.oy[idx],
            "traj_heading": self.oh[idx],
            "traj_valid": self.ov[idx],
            "width": float(self.ow[idx]),
            "length": float(self.ol[idx]),
        }


def _map_stat_key(bin_path: str):
    """Return stat-based cache key for regular .bin file, or None if missing/non-regular."""
    try:
        st = os.stat(bin_path)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    return (bin_path, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _preload_smart_maps_batch(
    bin_paths: list[str],
    map_codebook: dict,
    T_hist: int = 11,
) -> list[tuple[Optional[tuple], Optional[dict], Optional[_CompactScenarioObjects]]]:
    """Batch-load & tokenize closed-loop SMART maps in parallel C++ with stat-keyed LRU caching.

    Returns a list aligned with ``bin_paths`` of ``(bin_key, map_data, compact_objects)``.
    Entries for missing/non-regular/unreadable files return ``(None, None, None)``.
    """
    n = len(bin_paths)
    results: list[tuple[Optional[tuple], Optional[dict], Optional[_CompactScenarioObjects]]] = [
        (None, None, None)
    ] * n
    if n == 0:
        return results

    cb_id = id(map_codebook)
    t_hist_i = int(T_hist)
    miss_positions: list[int] = []
    miss_paths: list[str] = []
    miss_keys: list[tuple] = []
    miss_cache_keys: list[tuple] = []
    seen_miss: dict[tuple, list[int]] = {}

    for i, path in enumerate(bin_paths):
        bkey = _map_stat_key(path)
        if bkey is None:
            continue
        ckey = (*bkey, cb_id, t_hist_i)
        cached = _SMART_MAP_CACHE.get(ckey)
        if cached is not None:
            _SMART_MAP_CACHE.move_to_end(ckey)
            results[i] = (bkey, cached[0], cached[1])
        else:
            dup = seen_miss.get(ckey)
            if dup is not None:
                dup.append(i)
            else:
                seen_miss[ckey] = [i]
                miss_positions.append(i)
                miss_paths.append(path)
                miss_keys.append(bkey)
                miss_cache_keys.append(ckey)

    if not miss_paths:
        return results

    load_maps_op, _, _, _, match_map_mt_op, _ = _get_smart_cl_cpp_ops()
    sample_flat_f64_t = map_codebook.get("_sample_flat_f64_t")
    sample_sq_f64_t = map_codebook.get("_sample_sq_f64_t")
    map_cb_handle = int(map_codebook.get("_map_cb_handle", -1))

    if (
        load_maps_op is not None
        and match_map_mt_op is not None
        and sample_flat_f64_t is not None
        and sample_sq_f64_t is not None
    ):
        nw = _get_smart_cl_workers(len(miss_paths), max_workers=32)
        (
            obj_x, obj_y, obj_h, obj_v, obj_w, obj_l, obj_ptr,
            pt_pos, pt_ori, pt_traj_pos, pt_type, pt_pl_type, pt_side,
            pt_valid_mask, pt_pred_mask, pt_target_mask, pt_pl_idx,
            pt_ptr, pt_empty, ok_mask,
        ) = load_maps_op(miss_paths, t_hist_i, nw)

        M_tot = int(pt_ori.shape[0])
        if M_tot > 0:
            ori_np = pt_ori.numpy()
            cos_t = torch.from_numpy(np.cos(ori_np))
            sin_t = torch.from_numpy(np.sin(ori_np))
            all_tok_idx = match_map_mt_op(
                pt_traj_pos, cos_t, sin_t, sample_flat_f64_t, sample_sq_f64_t, map_cb_handle, nw
            )
        else:
            all_tok_idx = torch.empty((0,), dtype=torch.int64)

        obj_ptr_np = obj_ptr.numpy()
        pt_ptr_np = pt_ptr.numpy()
        pt_empty_np = pt_empty.numpy()
        ok_np = ok_mask.numpy()

        ox_np = obj_x.numpy()
        oy_np = obj_y.numpy()
        oh_np = obj_h.numpy()
        ov_np = obj_v.numpy()
        ow_np = obj_w.numpy()
        ol_np = obj_l.numpy()

        for mi in range(len(miss_paths)):
            if not ok_np[mi]:
                continue
            bkey = miss_keys[mi]
            ckey = miss_cache_keys[mi]
            m0 = int(pt_ptr_np[mi])
            m1 = int(pt_ptr_np[mi + 1])
            M = m1 - m0
            tok_slice = all_tok_idx[m0:m1]
            if pt_empty_np[mi] and M > 0:
                tok_slice = torch.zeros((M,), dtype=torch.int64)
            else:
                tok_slice = tok_slice.contiguous()
            pl_idx_slice = pt_pl_idx[m0:m1].contiguous()
            pos_slice = pt_pos[m0:m1].contiguous()
            ori_slice = pt_ori[m0:m1].contiguous()
            traj_slice = pt_traj_pos[m0:m1].contiguous()
            map_data = {
                "pt_token": {
                    "position": pos_slice,
                    "orientation": ori_slice,
                    "token_idx": tok_slice,
                    "type": pt_type[m0:m1].contiguous(),
                    "pl_type": pt_pl_type[m0:m1].contiguous(),
                    "side": pt_side[m0:m1].contiguous(),
                    "num_nodes": M,
                    "pt_valid_mask": pt_valid_mask[m0:m1].contiguous(),
                    "pt_pred_mask": pt_pred_mask[m0:m1].contiguous(),
                    "pt_target_mask": pt_target_mask[m0:m1].contiguous(),
                },
                "map_save": {
                    "traj_pos": traj_slice,
                    "traj_theta": ori_slice,
                },
                "token2pl_edge_index": torch.stack([torch.arange(M, dtype=torch.long), pl_idx_slice], dim=0),
            }
            o0 = int(obj_ptr_np[mi])
            o1 = int(obj_ptr_np[mi + 1])
            compact_objs = _CompactScenarioObjects(
                ox_np[o0:o1].copy(),
                oy_np[o0:o1].copy(),
                oh_np[o0:o1].copy(),
                ov_np[o0:o1].copy(),
                ow_np[o0:o1].copy(),
                ol_np[o0:o1].copy(),
            )
            if len(_SMART_MAP_CACHE) >= _SMART_MAP_CACHE_MAX:
                _SMART_MAP_CACHE.popitem(last=False)
            _SMART_MAP_CACHE[ckey] = (map_data, compact_objs)
            for pos_idx in seen_miss[ckey]:
                results[pos_idx] = (bkey, map_data, compact_objs)
        return results

    # Fallback: pure-Python binary reader + tokenize_roads
    for mi, path in enumerate(miss_paths):
        bkey = miss_keys[mi]
        ckey = miss_cache_keys[mi]
        scenario = read_binary_scenario(path)
        map_data = tokenize_roads(scenario["roads"], map_codebook)
        objs = scenario["objects"]
        if len(_SMART_MAP_CACHE) >= _SMART_MAP_CACHE_MAX:
            _SMART_MAP_CACHE.popitem(last=False)
        _SMART_MAP_CACHE[ckey] = (map_data, objs)
        for pos_idx in seen_miss[ckey]:
            results[pos_idx] = (bkey, map_data, objs)
    return results


def _load_smart_model_from_path(weights_path, device, adapter_path=None):
    """Build and load a SMART PredictionModel from ``.safetensors``, legacy ``.pt``, or PEFT adapter.

    Enforces mandatory ``merge_and_unload()`` and a hard runtime assertion guard so unmerged
    PEFT/LoRA adapters can never enter packed C++/CUDA SMART evaluation.
    """
    from pufferlib.checkpoints import (
        is_safetensors_path,
        load_safetensors_shared,
        peek_checkpoint_metadata,
    )
    from pufferlib.prediction.smart.peft_utils import (
        assert_no_unmerged_peft_adapters,
        is_peft_adapter_dir,
        load_and_merge_smart_adapter,
        read_peft_adapter_config,
    )

    resolved_weights = weights_path
    resolved_adapter = adapter_path
    if weights_path and is_peft_adapter_dir(weights_path):
        if resolved_adapter is not None:
            raise ValueError(
                f"Both weights_path ({weights_path}) and adapter_path ({adapter_path}) point to PEFT adapters."
            )
        resolved_adapter = weights_path
        adapter_cfg = read_peft_adapter_config(weights_path)
        base_from_cfg = adapter_cfg.get("base_model_name_or_path")
        if base_from_cfg and os.path.exists(str(base_from_cfg)):
            resolved_weights = str(base_from_cfg)
        else:
            raise ValueError(
                f"weights_path={weights_path!r} is a PEFT adapter directory without an existing "
                "base_model_name_or_path; pass the base weights as weights_path and the adapter as adapter_path."
            )

    if is_safetensors_path(resolved_weights):
        meta = peek_checkpoint_metadata(resolved_weights)
        model_cfg = meta.get("config", {})
        if "model" in model_cfg and isinstance(model_cfg["model"], dict):
            model_cfg = model_cfg["model"]
        model = PredictionModel(model_cfg).eval().to(device)
        state_dict = load_safetensors_shared(resolved_weights, device=device)
        model.load_state_dict(state_dict)
        epoch = meta.get("epoch", -1)
    else:
        ckpt = torch.load(resolved_weights, map_location="cpu", weights_only=False)
        model_cfg = ckpt.get("config", {})
        # Config may be nested with 'model' key (from .ini) or flat
        if "model" in model_cfg and isinstance(model_cfg["model"], dict):
            model_cfg = model_cfg["model"]
        model = PredictionModel(model_cfg)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        model.to(device)
        epoch = ckpt.get("epoch", -1)

    if resolved_adapter:
        model = load_and_merge_smart_adapter(model, resolved_adapter, device=device)

    assert_no_unmerged_peft_adapters(model, context="_load_smart_model_from_path")
    log.info("Loaded SMART model from %s (epoch %d)", resolved_weights, epoch)
    return model


def load_smart_model(weights_path, device="auto", adapter_path=None):
    """Load SMART model and codebooks once. Returns (model, motion_codebook_data, map_codebook)."""
    from pufferlib.hardware import is_auto, resolve_device
    from pufferlib.prediction.smart.peft_utils import (
        assert_no_unmerged_peft_adapters,
        load_and_merge_smart_adapter,
    )

    if is_auto(device):
        resolved = resolve_device("auto", workload="smart_inference")
    else:
        resolved = str(device).strip()
        if resolved.lower().startswith("cuda") and not torch.cuda.is_available():
            resolved = "cpu"
    device = torch.device(resolved)

    if weights_path:
        model = _load_smart_model_from_path(weights_path, device, adapter_path=adapter_path)
    else:
        model = PredictionModel({})
        model.eval()
        model.to(device)
        if adapter_path:
            model = load_and_merge_smart_adapter(model, adapter_path, device=device)
        log.info("Created SMART model with random weights (no checkpoint)")

    assert_no_unmerged_peft_adapters(model, context="load_smart_model")
    motion_codebook_data = load_motion_codebook()
    map_codebook = load_map_codebook()
    return model, motion_codebook_data, map_codebook


@dataclass
class SMARTConfig:
    """Configuration for SMART planner."""

    weights_path: str = ""
    adapter_path: str = ""
    device: str = "auto"
    batch_size: int | str = "auto"
    temperature: float = 1.0
    greedy: bool = False
    repredict_interval: int = 5  # Re-run inference every N steps (=shift for autoregressive)
    num_historical_steps: int = 11
    shift: int = 5
    # Proportional controller gains
    k_accel: float = 1.0
    k_steer: float = 2.0
    max_accel: float = 4.0  # m/s^2 (matches action space bounds)
    dt: float = 0.1  # Timestep in seconds


class HistoryBuffer:
    """Accumulates agent states over time for SMART inference."""

    def __init__(self, max_agents: int, max_steps: int, dt: float = 0.1):
        self.max_agents = max_agents
        self.max_steps = max_steps
        self.dt = float(dt)
        self.position = np.zeros((max_agents, max_steps, 2), dtype=np.float32)
        self.heading = np.zeros((max_agents, max_steps), dtype=np.float32)
        self.velocity = np.zeros((max_agents, max_steps, 2), dtype=np.float32)
        self.valid = np.zeros((max_agents, max_steps), dtype=bool)
        self.width = np.zeros(max_agents, dtype=np.float32)
        self.length = np.zeros(max_agents, dtype=np.float32)
        self.agent_type = np.zeros(max_agents, dtype=np.int32)  # raw entity type (1=veh, 2=ped, 3=cyc)
        self.num_agents = 0
        self.num_steps = 0

    def clear(self):
        if self.num_steps == 0 and self.num_agents == 0:
            return
        self.position[:] = 0
        self.heading[:] = 0
        self.velocity[:] = 0
        self.valid[:] = False
        self.agent_type[:] = 0
        self.num_agents = 0
        self.num_steps = 0

    def append(self, x, y, heading, width, length, num_agents, agent_type=None):
        """Append current agent states to history (sliding window when full)."""
        t = self.num_steps
        if t >= self.max_steps:
            if self.max_steps <= 0:
                return
            if self.max_steps > 1:
                self.position[:, :-1] = self.position[:, 1:]
                self.heading[:, :-1] = self.heading[:, 1:]
                self.velocity[:, :-1] = self.velocity[:, 1:]
                self.valid[:, :-1] = self.valid[:, 1:]
            t = self.max_steps - 1
            self.position[:, t] = 0.0
            self.heading[:, t] = 0.0
            self.velocity[:, t] = 0.0
            self.valid[:, t] = False
        n = min(num_agents, self.max_agents)
        self.num_agents = max(self.num_agents, n)

        self.position[:n, t, 0] = x[:n]
        self.position[:n, t, 1] = y[:n]
        self.heading[:n, t] = heading[:n]
        # Only mark agents with valid positions and non-zero dimensions
        # (removed agents have x=-10000, inactive slots have width/length=0)
        valid_t = (
            (x[:n] > -9000) & (y[:n] > -9000)
            & (width[:n] > 0) & (length[:n] > 0)
        )
        self.valid[:n, t] = valid_t
        # Only update static metadata for valid slots so occluded/absent agents keep prior width/length/type
        self.width[:n] = np.where(valid_t, width[:n], self.width[:n])
        self.length[:n] = np.where(valid_t, length[:n], self.length[:n])
        if agent_type is not None:
            self.agent_type[:n] = np.where(valid_t, agent_type[:n], self.agent_type[:n])

        # Compute velocity from position differences (only for valid agents)
        if t > 0:
            dt = self.dt if self.dt > 0.0 else 0.1
            valid_now = self.valid[:n, t] & self.valid[:n, t - 1]
            dx = self.position[:n, t, 0] - self.position[:n, t - 1, 0]
            dy = self.position[:n, t, 1] - self.position[:n, t - 1, 1]
            self.velocity[:n, t, 0] = np.where(valid_now, dx / dt, 0.0)
            self.velocity[:n, t, 1] = np.where(valid_now, dy / dt, 0.0)
        self.num_steps = t + 1


class SMARTPlanner(BasePlanner):
    """Planner using SMART prediction model.

    Predicts future trajectories for all agents using the SMART model,
    then converts predicted positions to actions via proportional control.
    """

    def __init__(
        self,
        env,
        agent_idx: int,
        action_lb: np.ndarray,
        action_ub: np.ndarray,
        config: SMARTConfig,
        model=None,
        motion_codebook_data=None,
        map_codebook=None,
        map_env_index: int = 0,
    ):
        super().__init__(
            horizon=config.num_historical_steps,
            action_dim=len(action_lb),
            action_lb=action_lb,
            action_ub=action_ub,
        )
        self.env = env
        self.agent_idx = agent_idx
        self.config = config
        self.neutral_action = np.array([0.0, 0.0], dtype=np.float32)
        self.map_env_index = map_env_index

        if model is not None:
            from pufferlib.prediction.smart.peft_utils import assert_no_unmerged_peft_adapters

            assert_no_unmerged_peft_adapters(model, context="SMARTPlanner.__init__")
            self.model = model
            _first_p = next(model.parameters(), None) if hasattr(model, "parameters") else None
            if _first_p is None and hasattr(model, "buffers"):
                _first_p = next(model.buffers(), None)
            self.device = _first_p.device if _first_p is not None else torch.device("cpu")
        else:
            from pufferlib.hardware import is_auto, resolve_device

            if is_auto(config.device):
                resolved_dev = resolve_device("auto", workload="smart_inference")
            else:
                resolved_dev = str(config.device).strip()
                if resolved_dev.lower().startswith("cuda") and not torch.cuda.is_available():
                    resolved_dev = "cpu"
            self.device = torch.device(resolved_dev)
            self.model = _load_smart_model_from_path(
                config.weights_path,
                self.device,
                adapter_path=config.adapter_path or None,
            )

        if motion_codebook_data is not None:
            self.motion_codebook_data = motion_codebook_data
            self.map_codebook = map_codebook
        else:
            self.motion_codebook_data = load_motion_codebook()
            self.map_codebook = load_map_codebook()
        self.motion_codebook_veh = self.motion_codebook_data["token"]["veh"]
        self._motion_handles = _resolve_motion_handles(self.motion_codebook_data)

        # State
        self.history = HistoryBuffer(
            max_agents=128,
            max_steps=200,  # enough for full sim (91 steps) with margin
            dt=config.dt,
        )
        self.map_data = None  # Cached tokenized roads
        self._scenario_objects = None
        self._predicted_positions = None  # (N, T_future, 2)
        self._predicted_headings = None  # (N, T_future)
        self._prediction_step = -1
        self._center_pos = None  # Scene center used for centering/un-centering
        self._valid_agent_map = None  # Mapping: filtered idx -> full idx
        self._map_loaded = False
        self._loaded_bin_key = None
        self._state_cap = 0
        self._state_bufs = None

    def reset(self):
        """Reset episode state while preserving immutable cached map data for the same map."""
        self.history.clear()
        self._predicted_positions = None
        self._predicted_headings = None
        self._prediction_step = -1
        self._center_pos = None
        self._valid_agent_map = None

    def _load_map(self):
        """Load and tokenize map data from .bin file (cached across rollouts on unchanged map)."""
        env = self.env
        idx = self.map_env_index
        map_id = env.map_ids[idx] if hasattr(env, "map_ids") and len(env.map_ids) > idx else 0
        bin_path = os.path.join(env.data_root, env.split, f"map_{map_id:06d}.bin")

        bin_key = _map_stat_key(bin_path)
        if bin_key is None:
            log.warning("Map .bin file not found or not regular: %s", bin_path)
            self.map_data = None
            self._scenario_objects = None
            self._map_loaded = False
            self._loaded_bin_key = None
            return

        if self._map_loaded and self._loaded_bin_key == bin_key:
            return

        cfg = getattr(self, "config", None)
        t_hist = int(cfg.num_historical_steps) if cfg is not None else 11
        loaded = _preload_smart_maps_batch([bin_path], self.map_codebook, T_hist=t_hist)[0]
        res_key, map_data, objs = loaded
        if res_key is None or map_data is None:
            log.warning("Map .bin file unreadable: %s", bin_path)
            self.map_data = None
            self._scenario_objects = None
            self._map_loaded = False
            self._loaded_bin_key = None
            return

        self.map_data = map_data
        self._scenario_objects = objs  # compact or dict list for history bootstrap
        self._map_loaded = True
        self._loaded_bin_key = bin_key
        log.debug("Loaded map tokens from %s", bin_path)

    def _bootstrap_speeds_from_state(self, cur_speeds, num_agents):
        """Fill cur_speeds for all agents from environment state (vx, vy).

        This is called once at bootstrap to get accurate initial speeds for
        all agents, not just the ego. Without this, backward extrapolation
        creates static histories for non-ego agents.
        """
        from pufferlib.ocean.drive import binding
        if hasattr(self.env, "c_envs") and hasattr(binding, "vec_get_active_agent_speeds"):
            buf = cur_speeds[:num_agents]
            if buf.dtype == np.float32 and buf.flags.c_contiguous:
                binding.vec_get_active_agent_speeds(self.env.c_envs, self.map_env_index, buf)
                return
        state = self.env.get_state()
        if isinstance(state, list):
            state = state[self.map_env_index] if state else {}
        entities = state.get("entities", [])
        active = state.get("active_agent_indices", [])
        for i, entity_idx in enumerate(active):
            if i >= num_agents:
                break
            if entity_idx < len(entities):
                e = entities[entity_idx]
                vx = e.get("vx", 0.0)
                vy = e.get("vy", 0.0)
                cur_speeds[i] = np.sqrt(vx**2 + vy**2)

    def _get_active_agent_indices(self):
        """Get the active_agent_indices mapping from the environment.

        Returns list of entity indices, where position i in the returned list
        corresponds to position i in _get_agent_states() output.
        """
        from pufferlib.ocean.drive import binding
        if hasattr(self.env, "c_envs") and hasattr(binding, "vec_get_active_agent_indices"):
            return binding.vec_get_active_agent_indices(self.env.c_envs, self.map_env_index)
        state = self.env.get_state()
        if isinstance(state, list):
            state = state[self.map_env_index] if state else {}
        return state.get("active_agent_indices", [])

    def _load_ground_truth_history(self):
        """Pre-fill history buffer with ground-truth historical data from .bin file.

        This breaks the closed-loop cold-start problem: without real historical
        velocities, SMART predicts stationary agents → controller follows →
        agents stay still. Ground-truth history gives SMART realistic motion
        context from step 0.

        Reorders .bin data to match active_agent_indices order (same order as
        _get_agent_states() returns).
        """
        if not hasattr(self, '_scenario_objects') or self._scenario_objects is None:
            return

        objects = self._scenario_objects
        T_hist = self.config.num_historical_steps  # 11

        # Get active agent mapping: position-in-active -> entity index (= .bin index)
        active_indices = self._get_active_agent_indices()
        if not active_indices:
            log.warning("No active_agent_indices, falling back to .bin order")
            active_indices = list(range(len(objects)))

        num_agents = len(active_indices)
        num_objects = len(objects)

        if isinstance(objects, _CompactScenarioObjects) and T_hist <= objects.ox.shape[1]:
            act_arr = np.asarray(active_indices, dtype=np.int64)
            in_b = (act_arr >= 0) & (act_arr < num_objects)
            safe_idx = np.where(in_b, act_arr, 0)
            w_all = np.where(in_b, objects.ow[safe_idx], 0.0).astype(np.float32, copy=False)
            l_all = np.where(in_b, objects.ol[safe_idx], 0.0).astype(np.float32, copy=False)
            ov_sel = objects.ov[safe_idx, :T_hist] & in_b[:, None]
            ox_sel = np.where(ov_sel, objects.ox[safe_idx, :T_hist], -10000.0).astype(np.float32, copy=False)
            oy_sel = np.where(ov_sel, objects.oy[safe_idx, :T_hist], -10000.0).astype(np.float32, copy=False)
            oh_sel = np.where(ov_sel, objects.oh[safe_idx, :T_hist], 0.0).astype(np.float32, copy=False)
            for t in range(T_hist):
                self.history.append(ox_sel[:, t], oy_sel[:, t], oh_sel[:, t], w_all, l_all, num_agents)
        else:
            for t in range(T_hist):
                x = np.full(num_agents, -10000.0, dtype=np.float32)
                y = np.full(num_agents, -10000.0, dtype=np.float32)
                h = np.zeros(num_agents, dtype=np.float32)
                w = np.zeros(num_agents, dtype=np.float32)
                l = np.zeros(num_agents, dtype=np.float32)

                for i, entity_idx in enumerate(active_indices):
                    if entity_idx >= num_objects:
                        continue
                    obj = objects[entity_idx]
                    if t < len(obj['traj_x']) and obj['traj_valid'][t]:
                        x[i] = obj['traj_x'][t]
                        y[i] = obj['traj_y'][t]
                        h[i] = obj['traj_heading'][t]
                    w[i] = obj['width']
                    l[i] = obj['length']

                self.history.append(x, y, h, w, l, num_agents)

        log.info("Bootstrapped GT history: %d steps, %d agents (reordered by active_agent_indices)",
                 T_hist, num_agents)

    def _load_ground_truth_predictions(self):
        """Load GT future trajectory (bin steps 11-90) as predictions for warm-up period."""
        if not hasattr(self, '_scenario_objects') or self._scenario_objects is None:
            return

        objects = self._scenario_objects
        if isinstance(objects, _CompactScenarioObjects):
            env = self.env
            idx = self.map_env_index
            map_id = env.map_ids[idx] if hasattr(env, "map_ids") and len(env.map_ids) > idx else 0
            bin_path = os.path.join(env.data_root, env.split, f"map_{map_id:06d}.bin")
            objects = read_binary_scenario(bin_path)["objects"]
        T_hist = self.config.num_historical_steps  # 11
        T_future = 80  # steps 11..90
        num_agents = min(len(objects), self.history.max_agents)

        positions = np.full((num_agents, T_future, 2), -10000.0, dtype=np.float32)
        headings = np.zeros((num_agents, T_future), dtype=np.float32)
        for j in range(num_agents):
            obj = objects[j]
            last_valid_pos = None
            last_valid_head = 0.0
            # Find last valid historical position as fallback
            for t in range(T_hist - 1, -1, -1):
                if obj['traj_valid'][t]:
                    last_valid_pos = np.array([obj['traj_x'][t], obj['traj_y'][t]])
                    last_valid_head = obj['traj_heading'][t]
                    break
            for t in range(T_future):
                bin_t = T_hist + t  # 11..90
                if bin_t < len(obj['traj_x']) and obj['traj_valid'][bin_t]:
                    positions[j, t, 0] = obj['traj_x'][bin_t]
                    positions[j, t, 1] = obj['traj_y'][bin_t]
                    headings[j, t] = obj['traj_heading'][bin_t]
                    last_valid_pos = positions[j, t].copy()
                    last_valid_head = headings[j, t]
                elif last_valid_pos is not None:
                    # Forward-fill: hold last valid position (agent stops)
                    positions[j, t] = last_valid_pos
                    headings[j, t] = last_valid_head

        self._predicted_positions = positions
        self._predicted_headings = headings
        log.debug("Loaded GT future predictions for %d agents", num_agents)

    def _get_agent_states(self):
        """Get current agent states from environment (for this map's agents only)."""
        env = self.env
        total_agents = env.num_agents
        if getattr(self, "_state_cap", 0) != total_agents or getattr(self, "_state_bufs", None) is None:
            self._state_cap = total_agents
            self._state_bufs = (
                np.empty(total_agents, dtype=np.float32),
                np.empty(total_agents, dtype=np.float32),
                np.empty(total_agents, dtype=np.float32),
                np.empty(total_agents, dtype=np.float32),
                np.empty(total_agents, dtype=np.int32),
                np.empty(total_agents, dtype=np.float32),
                np.empty(total_agents, dtype=np.float32),
                np.empty(total_agents, dtype=np.int32),
            )
        x, y, z, heading, ids, length, width, agent_type = self._state_bufs

        from pufferlib.ocean.drive import binding
        binding.vec_get_global_agent_state(
            env.c_envs, x, y, z, heading, ids, length, width, agent_type)

        # Slice to this map's agents
        idx = self.map_env_index
        cur = env.agent_offsets[idx]
        nxt = env.agent_offsets[idx + 1]
        num_agents = nxt - cur
        if not hasattr(self, '_agent_state_call_count'):
            self._agent_state_call_count = 0
        self._agent_state_call_count += 1
        if self._agent_state_call_count <= 3 and log.isEnabledFor(logging.INFO):
            log.info("_get_agent_states[%d]: total_agents=%d, offsets=[%d:%d], num_agents=%d",
                     self._agent_state_call_count, total_agents, cur, nxt, num_agents)
            log.info("  raw x[:5] = %s", x[:5])
            log.info("  sliced x[:5] = %s", x[cur:nxt][:5])
        return (x[cur:nxt], y[cur:nxt], heading[cur:nxt], width[cur:nxt],
                length[cur:nxt], num_agents, agent_type[cur:nxt])

    def _build_hetero_data(self) -> Optional[HeteroData]:
        """Build HeteroData from history buffer + cached map data.

        Only includes agents that were valid in at least one historical step
        (filters out inactive/removed agents). Stores a mapping from filtered
        indices back to full indices in self._valid_agent_map.
        """
        hist = self.history
        N = hist.num_agents
        T_hist = self.config.num_historical_steps
        T_future = 80
        T = T_hist + T_future
        shift = self.config.shift

        if N == 0 or hist.num_steps < T_hist:
            return None

        _, build_s1_op, build_fin_op, center_map_op, _, match_motion_mt_op = _get_smart_cl_cpp_ops()
        motion_handles = getattr(self, "_motion_handles", None)
        if motion_handles is None and hasattr(self, "motion_codebook_data"):
            motion_handles = _resolve_motion_handles(self.motion_codebook_data)
            self._motion_handles = motion_handles

        if (
            build_s1_op is not None
            and build_fin_op is not None
            and match_motion_mt_op is not None
            and motion_handles is not None
            and all(h > 0 for h in motion_handles)
        ):
            src_start = hist.num_steps - T_hist
            hp_t = torch.from_numpy(np.ascontiguousarray(hist.position[:N, src_start:hist.num_steps]))
            hh_t = torch.from_numpy(np.ascontiguousarray(hist.heading[:N, src_start:hist.num_steps]))
            hv_t = torch.from_numpy(np.ascontiguousarray(hist.velocity[:N, src_start:hist.num_steps]))
            hm_t = torch.from_numpy(np.ascontiguousarray(hist.valid[:N, src_start:hist.num_steps]))
            hw_t = torch.from_numpy(hist.width[:N])
            hl_t = torch.from_numpy(hist.length[:N])
            ha_t = torch.from_numpy(hist.agent_type[:N])
            off_t = torch.tensor([0, N], dtype=torch.int64)
            ego_loc = self.agent_idx if self.agent_idx < N else 0
            ego_t = torch.tensor([ego_loc], dtype=torch.int64)

            (
                position, heading, velocity, valid_mask, agent_type, shape_t, category,
                agent_valid_mask, token_pos, token_heading,
                _ab, _bptr, av_indices, center_pos_t, agent_center_pos, valid_agent_map_t,
                cur_x, cur_y, cur_h, valid_prev, prev_pos, prev_h, raw_hist_pos, raw_hist_head,
            ) = build_s1_op(hp_t, hh_t, hv_t, hm_t, hw_t, hl_t, ha_t, off_t, ego_t, T_hist, T_future, shift, 1)

            M = int(position.shape[0])
            if M == 0:
                return None

            self._valid_agent_map = valid_agent_map_t.numpy()
            self._center_pos = center_pos_t[0].numpy().copy()
            ego_idx = int(av_indices[0].item())

            num_tokens = (T - 1) // shift
            num_ht = (T_hist - 1) // shift
            token_idx = torch.zeros((M, num_tokens), dtype=torch.int64)
            if num_ht > 0:
                h_veh, h_ped, h_cyc = motion_handles
                cur_h_np = cur_h.numpy()
                cos_cur_t = torch.from_numpy(np.cos(cur_h_np))
                sin_cur_t = torch.from_numpy(np.sin(cur_h_np))
                prev_h_np = prev_h.numpy()
                cos_f32 = np.empty(M, dtype=np.float32)
                sin_f32 = np.empty(M, dtype=np.float32)
                cos_t = torch.from_numpy(cos_f32)
                sin_t = torch.from_numpy(sin_f32)
                hist_tok_idx = torch.empty((M, num_ht), dtype=torch.int64)
                matched_pos = torch.empty((M, num_ht, 2), dtype=torch.float32)
                matched_head = torch.empty((M, num_ht), dtype=torch.float32)
                for step_i in range(num_ht):
                    np.cos(prev_h_np, out=cos_f32)
                    np.sin(prev_h_np, out=sin_f32)
                    match_motion_mt_op(
                        cur_x, cur_y, cos_cur_t, sin_cur_t,
                        prev_pos, prev_h, cos_t, sin_t, valid_prev,
                        agent_type, _EMPTY_CENTER_F32,
                        h_veh, h_ped, h_cyc,
                        hist_tok_idx, matched_pos, matched_head,
                        step_i, 1,
                    )
                token_idx[:, :num_ht] = hist_tok_idx
                build_fin_op(
                    token_pos, token_heading, matched_pos, matched_head,
                    raw_hist_pos, raw_hist_head, agent_center_pos, 2.0, 1,
                )

            agent_store = NodeStore({
                "position": position,
                "heading": heading,
                "velocity": velocity,
                "valid_mask": valid_mask,
                "type": agent_type,
                "shape": shape_t,
                "category": category,
                "num_nodes": M,
                "av_index": ego_idx,
                "token_pos": token_pos,
                "token_heading": token_heading,
                "token_idx": token_idx,
                "agent_valid_mask": agent_valid_mask,
            })
            stores = {"agent": agent_store}

            if self.map_data is not None:
                pt_src = self.map_data["pt_token"]
                pt_store = NodeStore()
                if center_map_op is not None and "map_save" in self.map_data:
                    src_pos = pt_src["position"]
                    src_traj = self.map_data["map_save"]["traj_pos"]
                    pt_ptr_1 = torch.tensor([0, int(src_pos.shape[0])], dtype=torch.int64)
                    c_pos, c_traj = center_map_op(src_pos, src_traj, pt_ptr_1, center_pos_t, 1)
                    for key, val in pt_src.items():
                        pt_store[key] = c_pos if key == "position" else val
                    pt_store["traj_pos"] = c_traj
                else:
                    center_torch = center_pos_t[0]
                    for key, val in pt_src.items():
                        if key == "position":
                            val = val.clone()
                            val[:, :2] -= center_torch
                        pt_store[key] = val
                    if "map_save" in self.map_data:
                        traj_pos = self.map_data["map_save"]["traj_pos"].clone()
                        traj_pos -= center_torch.unsqueeze(0)
                        pt_store["traj_pos"] = traj_pos
                if "token2pl_edge_index" in self.map_data:
                    pt_store["polygon_idx"] = self.map_data["token2pl_edge_index"][1]
                stores["pt_token"] = pt_store

            return HeteroData(stores)

        # Fallback pure-Python path
        actual_steps = min(hist.num_steps, T_hist)

        # Build full-length arrays (T=91) with history filled, future zeroed
        position_full = np.zeros((N, T, 2), dtype=np.float32)
        heading_full = np.zeros((N, T), dtype=np.float32)
        velocity_full = np.zeros((N, T, 2), dtype=np.float32)
        valid_mask_full = np.zeros((N, T), dtype=bool)

        # Fill historical portion (right-aligned to T_hist)
        start = T_hist - actual_steps
        src_start = hist.num_steps - actual_steps
        position_full[:N, start:T_hist] = hist.position[:N, src_start:hist.num_steps]
        heading_full[:N, start:T_hist] = hist.heading[:N, src_start:hist.num_steps]
        velocity_full[:N, start:T_hist] = hist.velocity[:N, src_start:hist.num_steps]
        valid_mask_full[:N, start:T_hist] = hist.valid[:N, src_start:hist.num_steps]

        # Filter to only agents that are currently valid (last historical step)
        # This excludes removed/despawned agents whose ghost positions would
        # cause SMART to predict phantom trajectories
        currently_valid = valid_mask_full[:, T_hist - 1].copy()  # (N,)
        # Always include ego
        ego_idx_full = self.agent_idx if self.agent_idx < N else 0
        currently_valid[ego_idx_full] = True
        valid_indices = np.where(currently_valid)[0]  # indices into full array
        M = len(valid_indices)  # number of active agents

        if M == 0:
            return None

        # Store mapping: filtered index -> full index
        self._valid_agent_map = valid_indices
        # Ego index in filtered array
        ego_idx = int(np.where(valid_indices == ego_idx_full)[0][0])

        log.debug("_build_hetero_data: %d/%d agents active, ego %d->%d",
                  M, N, ego_idx_full, ego_idx)

        # Slice to active agents only
        position = position_full[valid_indices]
        heading = heading_full[valid_indices]
        velocity = velocity_full[valid_indices]
        valid_mask = valid_mask_full[valid_indices]

        # Fill shape (vectorized, constant over time)
        shape_arr = np.zeros((M, T, 3), dtype=np.float32)
        shape_arr[:, :, 0] = hist.width[valid_indices, np.newaxis]
        shape_arr[:, :, 1] = hist.length[valid_indices, np.newaxis]

        # Fill invalid positions with nearest valid (vectorized forward-fill)
        t_indices = np.arange(T)
        for i in range(M):
            v = valid_mask[i]
            if not v.any():
                continue
            first_valid = int(np.argmax(v))
            # Back-fill before first valid
            if first_valid > 0:
                position[i, :first_valid] = position[i, first_valid]
                heading[i, :first_valid] = heading[i, first_valid]
                velocity[i, :first_valid] = velocity[i, first_valid]
            # Forward-fill: build index array where each invalid step maps to
            # its nearest preceding valid step
            fill_idx = np.maximum.accumulate(np.where(v, t_indices, 0))
            position[i] = position[i, fill_idx]
            heading[i] = heading[i, fill_idx]
            velocity[i] = velocity[i, fill_idx]

        # Heading cleaning (matching dataset.py / original SMART):
        # If heading jumps by more than 1.0 rad between consecutive valid
        # frames, copy previous heading forward.
        for i in range(M):
            v = valid_mask[i]
            if not v.any():
                continue
            valid_indices_i = np.where(v)[0]
            prev_t = valid_indices_i[0]
            for t in valid_indices_i[1:]:
                hdiff = abs(heading[i, t] - heading[i, prev_t])
                hdiff = min(hdiff, 2 * np.pi - hdiff)
                if hdiff > 1.0:
                    heading[i, t] = heading[i, prev_t]
                prev_t = t

        # Scene center: ego at last historical step
        center_pos = position[ego_idx, T_hist - 1].copy()
        self._center_pos = center_pos.copy()

        # Compute motion tokens for HISTORICAL portion only (2 tokens, not 18).
        # The model generates future tokens autoregressively during inference.
        # Map raw entity types (1=veh, 2=ped, 3=cyc) to SMART indices (0, 1, 2)
        smart_types = np.clip(hist.agent_type[valid_indices] - 1, 0, 2)
        num_total_tokens = (T - 1) // shift  # 18
        token_data = compute_token_data(
            positions=position[:, :T_hist],
            headings=heading[:, :T_hist],
            valid_masks=valid_mask[:, :T_hist],
            shift=shift,
            codebook=self.motion_codebook_veh,
            agent_types=smart_types,
        )
        num_hist_tokens = token_data['token_idx'].shape[1]  # 2
        if num_hist_tokens < num_total_tokens:
            pad = torch.zeros(M, num_total_tokens - num_hist_tokens, dtype=torch.long)
            token_data['token_idx'] = torch.cat([token_data['token_idx'], pad], dim=1)

        # Center positions
        position -= center_pos[np.newaxis, np.newaxis, :]

        # Token positions/headings at shift boundaries
        shift_indices = list(range(shift, T, shift))
        num_tokens = len(shift_indices)
        # Use centered GT as fallback for future tokens (model zeros them anyway)
        token_pos = torch.from_numpy(position[:, shift_indices, :]).float()
        token_heading = torch.from_numpy(heading[:, shift_indices]).float()
        # Override historical tokens with matched codebook values (matching dataset.py:211-212)
        center_pos_torch = torch.from_numpy(center_pos).float()
        num_ht = min(token_data['token_pos'].shape[1], num_tokens)
        # Fall back to raw position when codebook quantization error is too large.
        # This prevents the model from starting predictions from a position
        # several meters away from the agent's actual location (happens when
        # heading diverges from direction of motion during initial steps).
        max_quant_err = 2.0  # meters
        for i in range(M):
            for ht_idx in range(num_ht):
                raw_global = position_full[valid_indices[i], shift_indices[ht_idx]]
                matched_global = token_data['token_pos'][i, ht_idx].numpy()
                err = np.sqrt(np.sum((raw_global - matched_global)**2))
                if err > max_quant_err:
                    token_data['token_pos'][i, ht_idx] = torch.tensor(
                        raw_global, dtype=torch.float32)
                    token_data['token_heading'][i, ht_idx] = float(
                        heading_full[valid_indices[i], shift_indices[ht_idx]])
                    log.debug("codebook fallback agent %d token %d: err=%.1fm", i, ht_idx, err)
        token_pos[:, :num_ht] = token_data['token_pos'] - center_pos_torch
        token_heading[:, :num_ht] = token_data['token_heading']

        # Token validity (vectorized)
        vm = valid_mask[:, shift_indices]
        vm_prev = valid_mask[:, [max(0, s - shift) for s in shift_indices]]
        token_valid = torch.from_numpy(vm & vm_prev)

        # Category: 3 = predict, 5 = SDC (ego agent)
        category = torch.full((M,), 3, dtype=torch.long)
        category[ego_idx] = 5

        # Build HeteroData
        data = HeteroData()
        data["agent"]["position"] = torch.from_numpy(position).float()
        data["agent"]["heading"] = torch.from_numpy(heading).float()
        data["agent"]["velocity"] = torch.from_numpy(velocity).float()
        data["agent"]["valid_mask"] = torch.from_numpy(valid_mask).bool()
        data["agent"]["type"] = torch.from_numpy(smart_types).long()
        data["agent"]["shape"] = torch.from_numpy(shape_arr).float()
        data["agent"]["category"] = category
        data["agent"]["num_nodes"] = M
        data["agent"]["av_index"] = ego_idx
        data["agent"]["token_pos"] = token_pos
        data["agent"]["token_heading"] = token_heading
        data["agent"]["token_idx"] = token_data["token_idx"]
        data["agent"]["agent_valid_mask"] = token_valid

        # Map tokens
        if self.map_data is not None:
            center_torch = torch.from_numpy(center_pos).float()
            for key, val in self.map_data["pt_token"].items():
                if key == "position":
                    val = val.clone()
                    val[:, :2] -= center_torch
                data["pt_token"][key] = val

            if "map_save" in self.map_data:
                traj_pos = self.map_data["map_save"]["traj_pos"].clone()
                traj_pos -= center_torch.unsqueeze(0)
                data["pt_token"]["traj_pos"] = traj_pos

            if "token2pl_edge_index" in self.map_data:
                data["pt_token"]["polygon_idx"] = self.map_data["token2pl_edge_index"][1]

        return data

    def prepare_step(self, current_step: int, prefetched_state=None) -> bool:
        """Prepare for inference: load map, get states, append to history.

        Returns True if this planner needs a new prediction this step.
        """
        if current_step == 0 or not self._map_loaded:
            self._load_map()
        if self.history.num_steps == 0:
            self._load_ground_truth_history()
        if prefetched_state is not None:
            x, y, heading, width, length, num_agents, agent_type = prefetched_state
        else:
            x, y, heading, width, length, num_agents, agent_type = self._get_agent_states()
        self.history.append(x, y, heading, width, length, num_agents, agent_type)

        should_predict = (
            self._predicted_positions is None
            or (current_step - self._prediction_step) >= self.config.repredict_interval
        )
        return should_predict and self.history.num_steps >= self.config.num_historical_steps

    def inject_predictions(self, pred_traj: np.ndarray, pred_head: np.ndarray,
                           current_step: int):
        """Inject externally-computed predictions (from batch inference).

        Args:
            pred_traj: (M, 80, 2) predicted positions in centered coords (filtered agents)
            pred_head: (M, 80) predicted headings (filtered agents)
            current_step: current simulation step
        """
        filtered_positions = pred_traj + self._center_pos[np.newaxis, np.newaxis, :]
        filtered_headings = pred_head

        # Map filtered predictions back to full agent indices.
        # Initialize with -10000 so the P-controller skips agents without predictions.
        N_full = self.history.num_agents
        num_steps = filtered_positions.shape[1]
        self._predicted_positions = np.full((N_full, num_steps, 2), -10000.0, dtype=np.float32)
        self._predicted_headings = np.zeros((N_full, num_steps), dtype=np.float32)
        valid_map = getattr(self, "_valid_agent_map", None)
        if valid_map is not None:
            vm = np.asarray(valid_map, dtype=np.intp)
            in_b = vm < N_full
            if np.any(in_b):
                self._predicted_positions[vm[in_b]] = filtered_positions[in_b]
                self._predicted_headings[vm[in_b]] = filtered_headings[in_b]
        else:
            n = min(filtered_positions.shape[0], N_full)
            self._predicted_positions[:n] = filtered_positions[:n]
            self._predicted_headings[:n] = filtered_headings[:n]
        self._prediction_step = current_step

    def _run_inference(self):
        """Run SMART inference for one token (repredict_interval steps).

        Only generates enough tokens to cover repredict_interval steps,
        enabling true autoregressive execution: predict → execute → feed back
        real positions → predict next token.
        """
        data = self._build_hetero_data()
        if data is None:
            return

        data = data.to(self.device)
        with torch.no_grad():
            result = self.model.inference(
                data,
                greedy=self.config.greedy,
                temperature=self.config.temperature,
                max_steps=self.config.repredict_interval,
            )

        # pred_traj is always (M, 80, 2) but only first num_generated steps are valid
        num_generated = min(
            math.ceil(self.config.repredict_interval / self.config.shift) * self.config.shift,
            result["pred_traj"].shape[1],
        )
        filtered_positions = result["pred_traj"][:, :num_generated].cpu().numpy()
        filtered_headings = result["pred_head"][:, :num_generated].cpu().numpy()

        # Un-center predictions
        filtered_positions = filtered_positions + self._center_pos[np.newaxis, np.newaxis, :]

        # Map filtered predictions back to full agent indices.
        # Initialize with -10000 so the P-controller skips agents without predictions.
        N_full = self.history.num_agents
        self._predicted_positions = np.full((N_full, num_generated, 2), -10000.0, dtype=np.float32)
        self._predicted_headings = np.zeros((N_full, num_generated), dtype=np.float32)
        valid_map = getattr(self, "_valid_agent_map", None)
        if valid_map is not None:
            vm = np.asarray(valid_map, dtype=np.intp)
            in_b = vm < N_full
            if np.any(in_b):
                self._predicted_positions[vm[in_b]] = filtered_positions[in_b]
                self._predicted_headings[vm[in_b]] = filtered_headings[in_b]
        else:
            n = min(filtered_positions.shape[0], N_full)
            self._predicted_positions[:n] = filtered_positions[:n]
            self._predicted_headings[:n] = filtered_headings[:n]

        if log.isEnabledFor(logging.INFO):
            ego_pred = self._predicted_positions[self.agent_idx]
            ego_cur = self.history.position[self.agent_idx, self.history.num_steps - 1]
            log.info(
                "inference: %d active, ego_idx=%d, ego_cur=(%.1f,%.1f), ego_pred[0]=(%.1f,%.1f), ego_pred[-1]=(%.1f,%.1f)",
                len(valid_map) if valid_map is not None else N_full,
                self.agent_idx, ego_cur[0], ego_cur[1],
                ego_pred[0, 0], ego_pred[0, 1], ego_pred[-1, 0], ego_pred[-1, 1],
            )

    def _positions_to_actions(
        self,
        agent_indices: np.ndarray,
        current_step: int,
        cur_positions: np.ndarray,
        cur_headings: np.ndarray,
        cur_speeds: np.ndarray,
    ) -> np.ndarray:
        """Convert predicted positions to (acceleration, steering) actions.

        Uses a proportional controller to track predicted positions.

        Args:
            agent_indices: (n,) which agents to control
            current_step: current simulation step
            cur_positions: (num_agents, 2) fresh positions from _get_agent_states
            cur_headings: (num_agents,) fresh headings from _get_agent_states
            cur_speeds: (num_agents,) speeds from obs[:, 2] * MAX_SPEED
        """
        n = len(agent_indices)
        actions = np.zeros((n, 2), dtype=np.float32)

        if self._predicted_positions is None or n == 0:
            return actions

        # Which sub-step of the prediction to use
        steps_since_prediction = current_step - self._prediction_step
        pred_idx = max(0, min(steps_since_prediction, self._predicted_positions.shape[1] - 1))

        cfg = self.config
        n_pred = self._predicted_positions.shape[0]
        idx_arr = np.asarray(agent_indices, dtype=np.intp)
        in_bounds = idx_arr < n_pred
        if not np.any(in_bounds):
            return actions

        valid_slots = np.nonzero(in_bounds)[0]
        ai = idx_arr[valid_slots]
        cur_x = cur_positions[ai, 0]
        cur_y = cur_positions[ai, 1]
        cur_h = cur_headings[ai]
        cur_spd = cur_speeds[ai]
        tgt_x = self._predicted_positions[ai, pred_idx, 0]
        tgt_y = self._predicted_positions[ai, pred_idx, 1]

        dx = tgt_x - cur_x
        dy = tgt_y - cur_y
        dist = np.sqrt(dx * dx + dy * dy)
        active = (tgt_x >= -9000.0) & (tgt_y >= -9000.0) & (dist >= 1e-4)
        if not np.any(active):
            return actions

        act_slots = valid_slots[active]
        adx = dx[active]
        ady = dy[active]
        adist = dist[active]
        acur_h = cur_h[active]
        acur_spd = cur_spd[active]

        desired_heading = np.arctan2(ady, adx)
        heading_error = (desired_heading - acur_h + np.pi) % (2.0 * np.pi) - np.pi
        steering = np.clip(heading_error * 2.0, -1.0, 1.0)

        desired_speed = adist / cfg.dt
        required_accel = (desired_speed - acur_spd) / cfg.dt
        acceleration = np.clip(required_accel / cfg.max_accel, -1.0, 1.0)

        actions[act_slots, 0] = acceleration
        actions[act_slots, 1] = steering
        return actions

    def plan(
        self,
        current_step: int = 0,
        obs: Optional[np.ndarray] = None,
        extract_trajectories: bool = False,
    ) -> np.ndarray:
        """Plan action(s) using SMART predictions.

        Supports both single (ego) and batch (traffic) modes:
        - Single obs (obs_dim,) -> returns (2,)
        - Batch obs (N, obs_dim) -> returns (N, 2)
        """
        # Lazy load map (also caches scenario objects for history bootstrap)
        if current_step == 0 or not self._map_loaded:
            self._load_map()

        # Get agent states from simulator
        x, y, heading, width, length, num_agents, agent_type = self._get_agent_states()
        cur_x, cur_y = x[:num_agents], y[:num_agents]
        cur_h = heading[:num_agents]
        cur_w, cur_l = width[:num_agents], length[:num_agents]

        # Get initial speeds from obs (needed for backward-extrapolation bootstrap)
        cur_speeds = np.zeros(num_agents, dtype=np.float32)
        if obs is not None:
            obs_2d = np.atleast_2d(obs)
            if obs.ndim >= 2:
                # Traffic mode: obs excludes ego (self.agent_idx).
                # Map obs rows back to internal agent indices, skipping ego.
                obs_row = 0
                for ai in range(num_agents):
                    if ai == self.agent_idx:
                        continue
                    if obs_row < obs_2d.shape[0]:
                        cur_speeds[ai] = obs_2d[obs_row, 2] * 100.0
                    obs_row += 1
            else:
                # Ego mode: obs[2] is ego's own speed
                cur_speeds[self.agent_idx] = obs_2d[0, 2] * 100.0
        # Override with history-based speeds when available (all agents, more accurate)
        if self.history.num_steps >= 2:
            t = self.history.num_steps - 1
            dx = self.history.position[:num_agents, t, 0] - self.history.position[:num_agents, t - 1, 0]
            dy = self.history.position[:num_agents, t, 1] - self.history.position[:num_agents, t - 1, 1]
            cur_speeds[:num_agents] = np.sqrt(dx**2 + dy**2) / self.config.dt

        # Bootstrap history on first call via backward-extrapolation.
        # Get all agent speeds from environment state (not just obs) for accuracy.
        if self.history.num_steps == 0:
            self._bootstrap_speeds_from_state(cur_speeds, num_agents)
            T_hist = self.config.num_historical_steps
            # Extrapolate T_hist-1 steps back (not T_hist) to avoid duplicating
            # the current position. The real append below fills the last slot,
            # giving T_hist total entries with proper velocity at the transition.
            vx_back = cur_speeds[:num_agents] * np.cos(cur_h)
            vy_back = cur_speeds[:num_agents] * np.sin(cur_h)
            for t_idx in range(T_hist - 1):
                dt_back = (T_hist - 1 - t_idx) * self.config.dt
                hist_x = cur_x - vx_back * dt_back
                hist_y = cur_y - vy_back * dt_back
                self.history.append(hist_x, hist_y, cur_h, cur_w, cur_l, num_agents, agent_type)

        # Append current agent states to history (accumulate real trajectory)
        self.history.append(cur_x, cur_y, cur_h, cur_w, cur_l, num_agents, agent_type)

        # Debug: log agent positions vs predictions for first few agents
        if current_step > 0 and self._predicted_positions is not None and log.isEnabledFor(logging.INFO):
            steps_since = current_step - self._prediction_step
            pidx = max(0, min(steps_since, self._predicted_positions.shape[1] - 1))
            for dbg_i in range(min(3, num_agents)):
                px, py = cur_x[dbg_i], cur_y[dbg_i]
                if dbg_i < self._predicted_positions.shape[0]:
                    tx, ty = self._predicted_positions[dbg_i, pidx, 0], self._predicted_positions[dbg_i, pidx, 1]
                    err = np.sqrt((px - tx)**2 + (py - ty)**2)
                    log.info("step %d agent %d: pos=(%.1f,%.1f) pred_target=(%.1f,%.1f) err=%.2fm pidx=%d",
                             current_step, dbg_i, px, py, tx, ty, err, pidx)

        # Re-predict if needed (autoregressive: every repredict_interval steps)
        should_predict = (
            self._predicted_positions is None
            or (current_step - self._prediction_step) >= self.config.repredict_interval
        )

        if should_predict and self.history.num_steps >= self.config.num_historical_steps:
            self._run_inference()
            self._prediction_step = current_step

        # Determine which agents we control
        if obs is not None and obs.ndim >= 2:
            # Build fresh state arrays for P-controller (batch traffic mode)
            cur_positions = np.stack([cur_x, cur_y], axis=-1)  # (M, 2)
            agent_indices = np.array(
                [i for i in range(num_agents) if i != self.agent_idx],
                dtype=np.int32)
            return self._positions_to_actions(agent_indices, current_step,
                                              cur_positions, cur_h, cur_speeds)

        # Single mode (ego): fast scalar P-controller matching _positions_to_actions exactly
        out = np.zeros(2, dtype=np.float32)
        pred_pos = self._predicted_positions
        ai = self.agent_idx
        if pred_pos is None or ai >= pred_pos.shape[0]:
            return out
        steps_since = current_step - self._prediction_step
        pred_idx = max(0, min(steps_since, pred_pos.shape[1] - 1))
        tgt_x = float(pred_pos[ai, pred_idx, 0])
        tgt_y = float(pred_pos[ai, pred_idx, 1])
        if tgt_x < -9000.0 or tgt_y < -9000.0:
            return out
        dx = np.float32(tgt_x) - cur_x[ai]
        dy = np.float32(tgt_y) - cur_y[ai]
        dist = float(np.sqrt(dx * dx + dy * dy))
        if dist < 1e-4:
            return out
        cfg = self.config
        desired_heading = float(np.arctan2(dy, dx))
        heading_error = (desired_heading - float(cur_h[ai]) + math.pi) % (2.0 * math.pi) - math.pi
        steering = max(-1.0, min(1.0, heading_error * 2.0))
        desired_speed = dist / cfg.dt
        required_accel = (desired_speed - float(cur_speeds[ai])) / cfg.dt
        acceleration = max(-1.0, min(1.0, required_accel / cfg.max_accel))
        out[0] = acceleration
        out[1] = steering
        return out

    def plot(self, ax, state, axis_limits=None):
        """Plot predicted trajectories."""
        if self._predicted_positions is None:
            return
        N = self._predicted_positions.shape[0]
        t = self.history.num_steps - 1
        if t < 0:
            return

        # Compute global→local offset using ego agent's current position.
        # Use the position from when predictions were made (_prediction_step)
        # to stay consistent with the prediction coordinate frame.
        entities = state.get("entities", [])
        active = state.get("active_agent_indices", [])
        if not active or self.agent_idx >= len(active) or active[self.agent_idx] >= len(entities):
            return
        ego_entity = entities[active[self.agent_idx]]
        local_x = ego_entity.get("x", 0)
        local_y = ego_entity.get("y", 0)
        global_x = self.history.position[self.agent_idx, t, 0]
        global_y = self.history.position[self.agent_idx, t, 1]
        offset = np.array([global_x - local_x, global_y - local_y], dtype=np.float32)

        # Plot predicted trajectories
        H_full = self._predicted_positions.shape[1]
        H_other = min(self.config.repredict_interval, H_full)

        for i in range(N):
            if not self.history.valid[i, t]:
                continue

            if i == self.agent_idx:
                # Ego trajectory: plot full prediction in blue
                traj = self._predicted_positions[i, :H_full] - offset
                ax.plot(traj[:, 0], traj[:, 1], "b-o", linewidth=2.5, alpha=0.9, markersize=4, zorder=95)
            else:
                traj = self._predicted_positions[i, :H_other] - offset
                # Skip if trajectory start is outside visible area
                if axis_limits is not None:
                    xmin, xmax, ymin, ymax = axis_limits
                    if traj[0, 0] < xmin or traj[0, 0] > xmax or traj[0, 1] < ymin or traj[0, 1] > ymax:
                        continue
                ax.plot(traj[:, 0], traj[:, 1], "g-", linewidth=1.5, alpha=0.7, zorder=90)

    @property
    def population_size(self) -> int:
        return 1

    @property
    def supports_trajectory_proposals(self) -> bool:
        return False


class BatchSMARTController:
    """Coordinates batched SMART inference across multiple maps.

    Each map has its own SMARTPlanner (with HistoryBuffer and map data).
    This controller collects their HeteroData, batches them via PyG
    Batch.from_data_list(), runs a single model.inference(), and
    distributes results back.
    """

    def __init__(self, planners, model, device, greedy=False, temperature=1.0,
                 inference_chunk_size="auto"):
        from pufferlib.hardware import resolve_batch_size

        self.planners = planners
        self.model = model
        self.device = device
        self.greedy = greedy
        self.temperature = temperature
        self.inference_chunk_size = resolve_batch_size(
            inference_chunk_size,
            workload="smart_inference",
            device=str(device),
        )
        self._state_cap = 0
        self._all_x = None
        self._all_y = None
        self._all_z = None
        self._all_h = None
        self._all_ids = None
        self._all_len = None
        self._all_wid = None
        self._all_type = None
        # Flat C++ batched controller state (activated only when all planners are uniform SMARTPlanners)
        self._fast_env_sig = None
        self._fast_map_keys = None
        self._master_map_slab: Optional[dict] = None
        self._chunk_map_cache: dict = {}
        self._flat_max_steps = 200
        self._flat_hx = None
        self._flat_hy = None
        self._flat_hh = None
        self._flat_hvx = None
        self._flat_hvy = None
        self._flat_hvalid = None
        self._flat_width = None
        self._flat_length = None
        self._flat_atype = None
        self._flat_tensors = None
        self._flat_num_steps = 0
        self._flat_pred_pos = None
        self._flat_pred_head = None
        self._flat_pred_step = -1
        self._flat_offsets_i64 = None
        self._flat_ego_local_i64 = None
        self._flat_offsets_t = None
        self._flat_ego_local_t = None
        self._fast_offsets_list: Optional[list[int]] = None
        self._fast_map_ids_list: Optional[list[int]] = None
        self._fast_static_ok: Optional[bool] = None
        self._fast_checked_offsets_id = None

    def _ensure_state_buffers(self, total_agents: int):
        if self._state_cap != total_agents:
            self._state_cap = total_agents
            self._all_x = np.empty(total_agents, dtype=np.float32)
            self._all_y = np.empty(total_agents, dtype=np.float32)
            self._all_z = np.empty(total_agents, dtype=np.float32)
            self._all_h = np.empty(total_agents, dtype=np.float32)
            self._all_ids = np.empty(total_agents, dtype=np.int32)
            self._all_len = np.empty(total_agents, dtype=np.float32)
            self._all_wid = np.empty(total_agents, dtype=np.float32)
            self._all_type = np.empty(total_agents, dtype=np.int32)

    def reset(self):
        self._flat_num_steps = 0
        self._flat_pred_pos = None
        self._flat_pred_head = None
        self._flat_pred_step = -1
        for p in self.planners:
            p.reset()

    def _can_use_fast_batch(self, env) -> bool:
        if Batch is not _ORIG_BATCH or not self.planners:
            return False
        if self._fast_static_ok is False:
            return False
        fused_op, _ = _get_smart_cl_fused_ops()
        if fused_op is None:
            return False
        offsets = getattr(env, "agent_offsets", None)
        if self._fast_static_ok is True and offsets is self._fast_checked_offsets_id:
            return True
        ops = _get_smart_cl_cpp_ops()
        if any(op is None for op in ops):
            return False
        K = len(self.planners)
        if offsets is None or len(offsets) < K + 1:
            return False
        p0 = self.planners[0]
        if type(p0) is not SMARTPlanner:
            self._fast_static_ok = False
            return False
        cfg0 = p0.config
        mcb0 = p0.map_codebook
        mh0 = getattr(p0, "_motion_handles", None)
        if mh0 is None or any(h <= 0 for h in mh0):
            return False
        for i, p in enumerate(self.planners):
            if type(p) is not SMARTPlanner:
                self._fast_static_ok = False
                return False
            n_i = int(offsets[i + 1]) - int(offsets[i])
            if n_i <= 0 or n_i > 128:
                return False
            c = p.config
            if (
                c.repredict_interval != cfg0.repredict_interval
                or c.num_historical_steps != cfg0.num_historical_steps
                or c.shift != cfg0.shift
                or c.dt != cfg0.dt
                or c.max_accel != cfg0.max_accel
                or p.map_codebook is not mcb0
                or getattr(p, "_motion_handles", None) != mh0
            ):
                self._fast_static_ok = False
                return False
        self._fast_static_ok = True
        self._fast_checked_offsets_id = offsets
        return True

    def _ensure_fast_maps_and_buffers(self, env) -> bool:
        """Batch-preload maps in parallel C++ and ensure flat buffers match ``env``."""
        K = len(self.planners)
        total_agents = int(env.num_agents)
        raw_offsets = env.agent_offsets
        raw_map_ids = getattr(env, "map_ids", None)
        if (
            self._flat_num_steps > 0
            and self._fast_env_sig is not None
            and self._fast_env_sig[0] == id(env)
            and self._fast_env_sig[1] == total_agents
            and self._flat_hx is not None
            and self._flat_hx.shape[1] == total_agents
            and self._master_map_slab is not None
            and isinstance(raw_offsets, list)
            and len(raw_offsets) == K + 1
            and raw_offsets == self._fast_offsets_list
            and (
                (raw_map_ids is None and self._fast_map_ids_list is None)
                or (isinstance(raw_map_ids, list) and raw_map_ids == self._fast_map_ids_list)
            )
        ):
            return True

        offsets = tuple(int(raw_offsets[i]) for i in range(K + 1))
        map_ids_t = tuple(int(m) for m in raw_map_ids) if raw_map_ids is not None else None
        env_sig = (id(env), total_agents, offsets, map_ids_t)
        cfg0 = self.planners[0].config
        T_hist = int(cfg0.num_historical_steps)

        need_map_check = (self._fast_env_sig != env_sig) or (self._flat_num_steps == 0)
        if need_map_check:
            bin_paths = []
            for p in self.planners:
                penv = p.env
                idx = p.map_env_index
                mid = penv.map_ids[idx] if hasattr(penv, "map_ids") and len(penv.map_ids) > idx else 0
                bin_paths.append(os.path.join(penv.data_root, penv.split, f"map_{mid:06d}.bin"))
            loaded = _preload_smart_maps_batch(bin_paths, self.planners[0].map_codebook, T_hist=T_hist)
            new_keys = []
            for p, (bkey, mdata, objs) in zip(self.planners, loaded):
                if bkey is None or mdata is None:
                    return False
                p.map_data = mdata
                p._scenario_objects = objs
                p._map_loaded = True
                p._loaded_bin_key = bkey
                new_keys.append(bkey)
            new_keys_t = tuple(new_keys)
            if new_keys_t != self._fast_map_keys or self._master_map_slab is None:
                self._fast_map_keys = new_keys_t
                self._master_map_slab = _pack_master_map_slab(self.planners)
                self._chunk_map_cache.clear()

        if self._fast_env_sig != env_sig or self._flat_hx is None or self._flat_hx.shape[1] != total_agents:
            self._fast_env_sig = env_sig
            self._fast_offsets_list = list(offsets)
            self._fast_map_ids_list = list(map_ids_t) if map_ids_t is not None else None
            self._flat_hx = np.zeros((self._flat_max_steps, total_agents), dtype=np.float32)
            self._flat_hy = np.zeros((self._flat_max_steps, total_agents), dtype=np.float32)
            self._flat_hh = np.zeros((self._flat_max_steps, total_agents), dtype=np.float32)
            self._flat_hvx = np.zeros((self._flat_max_steps, total_agents), dtype=np.float32)
            self._flat_hvy = np.zeros((self._flat_max_steps, total_agents), dtype=np.float32)
            self._flat_hvalid = np.zeros((self._flat_max_steps, total_agents), dtype=bool)
            self._flat_width = np.zeros(total_agents, dtype=np.float32)
            self._flat_length = np.zeros(total_agents, dtype=np.float32)
            self._flat_atype = np.zeros(total_agents, dtype=np.int32)
            self._refresh_flat_tensor_views()
            self._flat_offsets_i64 = np.asarray(offsets, dtype=np.int64)
            self._flat_ego_local_i64 = np.asarray([int(p.agent_idx) for p in self.planners], dtype=np.int64)
            self._flat_offsets_t = torch.from_numpy(self._flat_offsets_i64)
            self._flat_ego_local_t = torch.from_numpy(self._flat_ego_local_i64)
            self._flat_num_steps = 0
            self._flat_pred_pos = None
            self._flat_pred_head = None
            self._flat_pred_step = -1
        return True

    def _refresh_flat_tensor_views(self) -> None:
        self._flat_tensors = (
            torch.from_numpy(self._flat_hx),
            torch.from_numpy(self._flat_hy),
            torch.from_numpy(self._flat_hh),
            torch.from_numpy(self._flat_hvx),
            torch.from_numpy(self._flat_hvy),
            torch.from_numpy(self._flat_hvalid),
            torch.from_numpy(self._flat_width),
            torch.from_numpy(self._flat_length),
            torch.from_numpy(self._flat_atype),
        )

    def _get_chunk_map_slab(self, c0: int, c1: int) -> dict:
        """Return zero-copy map slice metadata for contiguous planner slice ``[c0:c1]``."""
        key = (c0, c1)
        cached = self._chunk_map_cache.get(key)
        if cached is not None:
            return cached
        master = self._master_map_slab
        pt_ptr_all = master["pt_ptr"]
        p0 = int(pt_ptr_all[c0].item())
        p1 = int(pt_ptr_all[c1].item())
        K_c = c1 - c0
        if K_c == 1:
            pt = self.planners[c0].map_data["pt_token"]
            slab = {
                "K": 1,
                "pt_starts": pt_ptr_all[c0:c1],
                "pt_ends": pt_ptr_all[c0 + 1:c1 + 1],
                "pt_token": pt,
                "polygon_idx": self.planners[c0].map_data["token2pl_edge_index"][1],
            }
        else:
            pt_counts = master["pt_counts"][c0:c1]
            pt_ptr = pt_ptr_all[c0:c1 + 1] - p0
            pt_batch = torch.arange(K_c, dtype=torch.int64).repeat_interleave(pt_counts)
            counts_sub = master["pt_counts_list"][c0:c1]
            slab = {
                "K": K_c,
                "pt_starts": pt_ptr_all[c0:c1],
                "pt_ends": pt_ptr_all[c0 + 1:c1 + 1],
                "orientation": master["orientation"][p0:p1],
                "token_idx": master["token_idx"][p0:p1],
                "type": master["type"][p0:p1],
                "pl_type": master["pl_type"][p0:p1],
                "side": master["side"][p0:p1],
                "pt_valid_mask": master["pt_valid_mask"][p0:p1],
                "pt_pred_mask": master["pt_pred_mask"][p0:p1],
                "pt_target_mask": master["pt_target_mask"][p0:p1],
                "polygon_idx": master["polygon_idx"][p0:p1],
                "num_nodes": pt_counts,
                "batch": pt_batch,
                "ptr": pt_ptr,
                "max_nodes": max(counts_sub) if counts_sub else 0,
            }
        self._chunk_map_cache[key] = slab
        return slab

    def _bootstrap_flat_gt_history(self, env, T_hist: int) -> None:
        """Vectorized GT historical bootstrap into time-major flat buffers."""
        from pufferlib.ocean.drive import binding

        K = len(self.planners)
        offsets = self._flat_offsets_i64
        total_agents = int(env.num_agents)
        self._flat_hx[:T_hist] = 0.0
        self._flat_hy[:T_hist] = 0.0
        self._flat_hh[:T_hist] = 0.0
        self._flat_hvx[:T_hist] = 0.0
        self._flat_hvy[:T_hist] = 0.0
        self._flat_hvalid[:T_hist] = False
        self._flat_width[:] = 0.0
        self._flat_length[:] = 0.0
        self._flat_atype[:] = 0

        has_fast_idx = hasattr(env, "c_envs") and hasattr(binding, "vec_get_active_agent_indices")
        for i, p in enumerate(self.planners):
            cur = int(offsets[i])
            nxt = int(offsets[i + 1])
            n_agents = nxt - cur
            objs = p._scenario_objects
            if objs is None:
                continue
            active_indices = (
                binding.vec_get_active_agent_indices(env.c_envs, p.map_env_index)
                if has_fast_idx
                else p._get_active_agent_indices()
            )
            if not active_indices:
                active_indices = list(range(len(objs)))
            m = min(len(active_indices), n_agents)
            num_objects = len(objs)
            if isinstance(objs, _CompactScenarioObjects) and T_hist <= objs.ox.shape[1]:
                act_arr = np.asarray(active_indices[:m], dtype=np.int64)
                in_b = (act_arr >= 0) & (act_arr < num_objects)
                safe_idx = np.where(in_b, act_arr, 0)
                w = np.where(in_b, objs.ow[safe_idx], 0.0).astype(np.float32, copy=False)
                l = np.where(in_b, objs.ol[safe_idx], 0.0).astype(np.float32, copy=False)
                ov = objs.ov[safe_idx, :T_hist] & in_b[:, None]
                ox = np.where(ov, objs.ox[safe_idx, :T_hist], -10000.0).astype(np.float32, copy=False)
                oy = np.where(ov, objs.oy[safe_idx, :T_hist], -10000.0).astype(np.float32, copy=False)
                oh = np.where(ov, objs.oh[safe_idx, :T_hist], 0.0).astype(np.float32, copy=False)
                self._flat_hx[:T_hist, cur:cur + m] = ox.T
                self._flat_hy[:T_hist, cur:cur + m] = oy.T
                self._flat_hh[:T_hist, cur:cur + m] = oh.T
                self._flat_width[cur:cur + m] = w
                self._flat_length[cur:cur + m] = l
            else:
                self._flat_hx[:T_hist, cur:cur + m] = -10000.0
                self._flat_hy[:T_hist, cur:cur + m] = -10000.0
                for j in range(m):
                    eidx = active_indices[j]
                    if eidx < 0 or eidx >= num_objects:
                        continue
                    obj = objs[eidx]
                    self._flat_width[cur + j] = obj["width"]
                    self._flat_length[cur + j] = obj["length"]
                    tx = obj["traj_x"]
                    ty = obj["traj_y"]
                    th = obj["traj_heading"]
                    tv = obj["traj_valid"]
                    lim = min(T_hist, len(tx))
                    for t in range(lim):
                        if tv[t]:
                            self._flat_hx[t, cur + j] = tx[t]
                            self._flat_hy[t, cur + j] = ty[t]
                            self._flat_hh[t, cur + j] = th[t]

        # Vectorized validity & velocity matching HistoryBuffer.append() across all agents
        w_pos = (self._flat_width > 0.0) & (self._flat_length > 0.0)
        self._flat_hvalid[:T_hist] = (
            (self._flat_hx[:T_hist] > -9000.0)
            & (self._flat_hy[:T_hist] > -9000.0)
            & w_pos[None, :]
        )
        if T_hist > 1:
            v_pair = self._flat_hvalid[1:T_hist] & self._flat_hvalid[:T_hist - 1]
            dx = self._flat_hx[1:T_hist] - self._flat_hx[:T_hist - 1]
            dy = self._flat_hy[1:T_hist] - self._flat_hy[:T_hist - 1]
            self._flat_hvx[1:T_hist] = np.where(v_pair, dx / 0.1, 0.0)
            self._flat_hvy[1:T_hist] = np.where(v_pair, dy / 0.1, 0.0)
        self._flat_num_steps = T_hist
        if total_agents > 0:
            log.debug("Bootstrapped flat GT history: %d steps, %d maps, %d agents", T_hist, K, total_agents)

    def _ensure_flat_step_capacity(self, t_slot: int) -> None:
        if t_slot < self._flat_max_steps:
            return
        new_cap = max(self._flat_max_steps * 2, t_slot + 16)
        n_ag = self._flat_hx.shape[1]
        old_cap = self._flat_max_steps
        new_hx = np.zeros((new_cap, n_ag), dtype=np.float32)
        new_hy = np.zeros((new_cap, n_ag), dtype=np.float32)
        new_hh = np.zeros((new_cap, n_ag), dtype=np.float32)
        new_hvx = np.zeros((new_cap, n_ag), dtype=np.float32)
        new_hvy = np.zeros((new_cap, n_ag), dtype=np.float32)
        new_hv = np.zeros((new_cap, n_ag), dtype=bool)
        new_hx[:old_cap] = self._flat_hx
        new_hy[:old_cap] = self._flat_hy
        new_hh[:old_cap] = self._flat_hh
        new_hvx[:old_cap] = self._flat_hvx
        new_hvy[:old_cap] = self._flat_hvy
        new_hv[:old_cap] = self._flat_hvalid
        self._flat_hx = new_hx
        self._flat_hy = new_hy
        self._flat_hh = new_hh
        self._flat_hvx = new_hvx
        self._flat_hvy = new_hvy
        self._flat_hvalid = new_hv
        self._flat_max_steps = new_cap
        self._refresh_flat_tensor_views()

    def _step_fast(self, current_step, env, obs, all_x, all_y, all_h, all_wid, all_len, all_type):
        """Fused flat C++ batched SMART controller step (zero per-map HeteroData/Batch.from_data_list)."""
        K = len(self.planners)
        total_agents = int(env.num_agents)
        actions = np.zeros((total_agents, 2), dtype=np.float32)
        cfg = self.planners[0].config
        T_hist = int(cfg.num_historical_steps)
        T_future = 80
        shift = int(cfg.shift)
        repredict = int(cfg.repredict_interval)

        if self._flat_num_steps == 0:
            self._ensure_flat_step_capacity(T_hist + 1)
            self._bootstrap_flat_gt_history(env, T_hist)

        # Append live step to time-major flat history buffer (contiguous row writes)
        t_slot = self._flat_num_steps
        self._ensure_flat_step_capacity(t_slot)
        self._flat_hx[t_slot] = all_x
        self._flat_hy[t_slot] = all_y
        self._flat_hh[t_slot] = all_h
        self._flat_width[:] = all_wid
        self._flat_length[:] = all_len
        self._flat_atype[:] = all_type
        v_now = (all_x > -9000.0) & (all_y > -9000.0) & (all_wid > 0.0) & (all_len > 0.0)
        self._flat_hvalid[t_slot] = v_now
        if t_slot > 0:
            dt_vel = float(cfg.dt) if float(cfg.dt) > 0.0 else 0.1
            v_pair = v_now & self._flat_hvalid[t_slot - 1]
            dx = all_x - self._flat_hx[t_slot - 1]
            dy = all_y - self._flat_hy[t_slot - 1]
            self._flat_hvx[t_slot] = np.where(v_pair, dx / dt_vel, 0.0)
            self._flat_hvy[t_slot] = np.where(v_pair, dy / dt_vel, 0.0)
        self._flat_num_steps = t_slot + 1

        should_predict = (
            self._flat_pred_pos is None
            or (current_step - self._flat_pred_step) >= repredict
        ) and self._flat_num_steps >= T_hist

        if should_predict:
            fused_op, _ = _get_smart_cl_fused_ops()
            h_veh, h_ped, h_cyc = self.planners[0]._motion_handles
            offsets = self._flat_offsets_i64
            offsets_t = self._flat_offsets_t
            ego_loc_all_t = self._flat_ego_local_t
            hx_t, hy_t, hh_t, hvx_t, hvy_t, hm_t, hw_t, hl_t, ha_t = self._flat_tensors
            master = self._master_map_slab
            m_pt_pos = master["src_pos"]
            m_pt_traj = master["src_traj"]
            src_s = self._flat_num_steps - T_hist

            chunk_size = self.inference_chunk_size
            is_cuda = isinstance(self.device, torch.device) and self.device.type == "cuda"
            if not is_cuda and isinstance(self.device, str):
                is_cuda = self.device.strip().lower().startswith("cuda")
            needs_dev_move = is_cuda or (str(self.device).strip().lower() != "cpu")

            if self._flat_pred_pos is not None:
                self._flat_pred_pos.fill(-10000.0)
                self._flat_pred_head.fill(0.0)

            chunk_start = 0
            pred_steps_out = None
            while chunk_start < K:
                chunk_end = min(chunk_start + chunk_size, K)
                actual_chunk = chunk_end - chunk_start
                nw = _get_smart_cl_workers(actual_chunk, max_workers=32, items_per_worker=1)
                slab = self._get_chunk_map_slab(chunk_start, chunk_end)

                (
                    position, heading, velocity, valid_mask, agent_type, shape_t, category,
                    agent_valid_mask, token_pos, token_heading, token_idx,
                    agent_batch, batch_ptr, av_indices, center_pos_t, agent_center_pos, valid_agent_map_t,
                    c_pt_pos, c_pt_traj,
                ) = fused_op(
                    hx_t, hy_t, hh_t, hvx_t, hvy_t, hm_t, hw_t, hl_t, ha_t,
                    offsets_t[chunk_start:chunk_end], offsets_t[chunk_start + 1:chunk_end + 1],
                    ego_loc_all_t[chunk_start:chunk_end],
                    src_s, T_hist, T_future, shift, h_veh, h_ped, h_cyc, 2.0,
                    m_pt_pos, m_pt_traj, slab["pt_starts"], slab["pt_ends"], nw,
                )

                M_tot = int(position.shape[0])
                if M_tot == 0:
                    cp_np = center_pos_t.numpy()
                    for local_k in range(actual_chunk):
                        pi = chunk_start + local_k
                        p = self.planners[pi]
                        if self._flat_pred_pos is not None:
                            a0 = int(offsets[pi])
                            a1 = int(offsets[pi + 1])
                            p._predicted_positions = self._flat_pred_pos[a0:a1]
                            p._predicted_headings = self._flat_pred_head[a0:a1]
                        p._prediction_step = current_step
                        p._center_pos = cp_np[local_k].copy()
                    chunk_start = chunk_end
                    continue

                batch_data = None
                result = None
                try:
                    if actual_chunk == 1:
                        pt_src = slab["pt_token"]
                        pt_store = NodeStore({
                            "position": c_pt_pos,
                            "orientation": pt_src["orientation"],
                            "token_idx": pt_src["token_idx"],
                            "type": pt_src["type"],
                            "pl_type": pt_src["pl_type"],
                            "side": pt_src["side"],
                            "num_nodes": pt_src["num_nodes"],
                            "pt_valid_mask": pt_src["pt_valid_mask"],
                            "pt_pred_mask": pt_src["pt_pred_mask"],
                            "pt_target_mask": pt_src["pt_target_mask"],
                            "traj_pos": c_pt_traj,
                            "polygon_idx": slab["polygon_idx"],
                        })
                        ag_store = NodeStore({
                            "position": position,
                            "heading": heading,
                            "velocity": velocity,
                            "valid_mask": valid_mask,
                            "type": agent_type,
                            "shape": shape_t,
                            "category": category,
                            "num_nodes": M_tot,
                            "av_index": int(av_indices[0].item()),
                            "token_pos": token_pos,
                            "token_heading": token_heading,
                            "token_idx": token_idx,
                            "agent_valid_mask": agent_valid_mask,
                        })
                        batch_data = HeteroData({"agent": ag_store, "pt_token": pt_store})
                        if needs_dev_move:
                            batch_data = batch_data.to(self.device)
                    else:
                        ag_counts = batch_ptr[1:] - batch_ptr[:-1]
                        ag_store = NodeStore({
                            "position": position,
                            "heading": heading,
                            "velocity": velocity,
                            "valid_mask": valid_mask,
                            "type": agent_type,
                            "shape": shape_t,
                            "category": category,
                            "num_nodes": ag_counts,
                            "av_index": av_indices,
                            "token_pos": token_pos,
                            "token_heading": token_heading,
                            "token_idx": token_idx,
                            "agent_valid_mask": agent_valid_mask,
                            "batch": agent_batch,
                            "ptr": batch_ptr,
                        })
                        pt_store = NodeStore({
                            "position": c_pt_pos,
                            "orientation": slab["orientation"],
                            "token_idx": slab["token_idx"],
                            "type": slab["type"],
                            "pl_type": slab["pl_type"],
                            "side": slab["side"],
                            "num_nodes": slab["num_nodes"],
                            "pt_valid_mask": slab["pt_valid_mask"],
                            "pt_pred_mask": slab["pt_pred_mask"],
                            "pt_target_mask": slab["pt_target_mask"],
                            "traj_pos": c_pt_traj,
                            "polygon_idx": slab["polygon_idx"],
                            "batch": slab["batch"],
                            "ptr": slab["ptr"],
                        })
                        pt_ptr_c = slab["ptr"]
                        batch_data = Batch(
                            {"agent": ag_store, "pt_token": pt_store},
                            num_graphs=actual_chunk,
                            slice_dict={
                                "agent": {
                                    "position": batch_ptr,
                                    "heading": batch_ptr,
                                    "velocity": batch_ptr,
                                    "valid_mask": batch_ptr,
                                    "type": batch_ptr,
                                    "shape": batch_ptr,
                                    "category": batch_ptr,
                                    "token_pos": batch_ptr,
                                    "token_heading": batch_ptr,
                                    "token_idx": batch_ptr,
                                    "agent_valid_mask": batch_ptr,
                                },
                                "pt_token": {
                                    "position": pt_ptr_c,
                                    "orientation": pt_ptr_c,
                                    "token_idx": pt_ptr_c,
                                    "type": pt_ptr_c,
                                    "pl_type": pt_ptr_c,
                                    "side": pt_ptr_c,
                                    "pt_valid_mask": pt_ptr_c,
                                    "pt_pred_mask": pt_ptr_c,
                                    "pt_target_mask": pt_ptr_c,
                                    "traj_pos": pt_ptr_c,
                                    "polygon_idx": pt_ptr_c,
                                },
                            },
                            max_graph_nodes={
                                "agent": int(ag_counts.max().item()) if actual_chunk > 0 else 0,
                                "pt_token": slab["max_nodes"],
                            },
                        )
                        if needs_dev_move:
                            batch_data = batch_data.to(self.device)

                    with torch.no_grad():
                        result = self.model.inference(
                            batch_data,
                            greedy=self.greedy,
                            temperature=self.temperature,
                            max_steps=repredict,
                        )

                    pt = result["pred_traj"].cpu().numpy()
                    ph = result["pred_head"].cpu().numpy()
                except torch.OutOfMemoryError:
                    batch_data = None
                    result = None
                    if is_cuda and torch.cuda.is_initialized():
                        torch.cuda.empty_cache()
                    if not is_cuda or actual_chunk <= 1:
                        raise
                    next_chunk = max(1, actual_chunk // 2)
                    if next_chunk >= 8:
                        next_chunk = (next_chunk // 8) * 8
                    log.warning(
                        "BatchSMARTController CUDA OOM at chunk_size=%d (actual_chunk=%d); retrying with chunk_size=%d",
                        chunk_size,
                        actual_chunk,
                        next_chunk,
                    )
                    chunk_size = next_chunk
                    self.inference_chunk_size = next_chunk
                    continue

                batch_data = None
                result = None

                # Allocate flat prediction buffers once per repredict step (exact -10000 sentinel)
                if pred_steps_out is None:
                    pred_steps_out = int(pt.shape[1])
                    if (
                        self._flat_pred_pos is None
                        or self._flat_pred_pos.shape != (total_agents, pred_steps_out, 2)
                    ):
                        self._flat_pred_pos = np.full(
                            (total_agents, pred_steps_out, 2), -10000.0, dtype=np.float32
                        )
                        self._flat_pred_head = np.zeros((total_agents, pred_steps_out), dtype=np.float32)
                    else:
                        self._flat_pred_pos.fill(-10000.0)
                        self._flat_pred_head.fill(0.0)

                # Vectorized un-centering & flat scatter across the entire chunk
                if M_tot > 0:
                    acp_np = agent_center_pos.numpy()
                    pt_global = pt + acp_np[:, np.newaxis, :]
                    b_idx_np = agent_batch.numpy()
                    vam_np = valid_agent_map_t.numpy()
                    flat_dst = offsets[chunk_start + b_idx_np] + vam_np
                    self._flat_pred_pos[flat_dst] = pt_global
                    self._flat_pred_head[flat_dst] = ph

                # Mirror lightweight views onto individual planners for viz/test compatibility
                cp_np = center_pos_t.numpy()
                for local_k in range(actual_chunk):
                    pi = chunk_start + local_k
                    p = self.planners[pi]
                    a0 = int(offsets[pi])
                    a1 = int(offsets[pi + 1])
                    p._predicted_positions = self._flat_pred_pos[a0:a1]
                    p._predicted_headings = self._flat_pred_head[a0:a1]
                    p._prediction_step = current_step
                    p._center_pos = cp_np[local_k].copy()

                chunk_start = chunk_end

            self._flat_pred_step = current_step

        # Phase 4: Vectorized P-controller across ALL total_agents in one pass
        if self._flat_pred_pos is not None and self._flat_pred_pos.shape[1] > 0 and total_agents > 0:
            steps_since = current_step - self._flat_pred_step
            pred_idx = max(0, min(steps_since, self._flat_pred_pos.shape[1] - 1))
            tgt_x = self._flat_pred_pos[:, pred_idx, 0]
            tgt_y = self._flat_pred_pos[:, pred_idx, 1]
            dx = tgt_x - all_x
            dy = tgt_y - all_y
            dist = np.sqrt(dx * dx + dy * dy)
            active = (tgt_x >= -9000.0) & (tgt_y >= -9000.0) & (dist >= 1e-4)
            if np.any(active):
                adx = dx[active]
                ady = dy[active]
                adist = dist[active]
                acur_h = all_h[active]
                if obs is not None and obs.ndim >= 2 and obs.shape[0] >= total_agents and obs.shape[1] > 2:
                    acur_spd = obs[active, 2] * 100.0
                else:
                    acur_spd = np.zeros(adx.shape, dtype=np.float32)
                desired_heading = np.arctan2(ady, adx)
                heading_error = (desired_heading - acur_h + np.pi) % (2.0 * np.pi) - np.pi
                steering = np.clip(heading_error * 2.0, -1.0, 1.0)
                desired_speed = adist / cfg.dt
                required_accel = (desired_speed - acur_spd) / cfg.dt
                acceleration = np.clip(required_accel / cfg.max_accel, -1.0, 1.0)
                actions[active, 0] = acceleration
                actions[active, 1] = steering

        return actions

    def step(self, current_step, env, obs):
        """Run one batched inference step for all maps.

        Returns:
            actions: np.ndarray (total_agents, 2)
        """
        from pufferlib.ocean.drive import binding
        total_agents = env.num_agents

        # Fetch global agent state ONCE for all maps (reused in Phase 1 and Phase 4)
        self._ensure_state_buffers(total_agents)
        all_x = self._all_x
        all_y = self._all_y
        all_z = self._all_z
        all_h = self._all_h
        all_ids = self._all_ids
        all_len = self._all_len
        all_wid = self._all_wid
        all_type = self._all_type
        binding.vec_get_global_agent_state(
            env.c_envs, all_x, all_y, all_z, all_h, all_ids, all_len, all_wid, all_type)

        if self._can_use_fast_batch(env) and self._ensure_fast_maps_and_buffers(env):
            return self._step_fast(
                current_step, env, obs, all_x, all_y, all_h, all_wid, all_len, all_type
            )

        actions = np.zeros((total_agents, 2), dtype=np.float32)

        # Phase 1: Prepare all planners (append history using pre-fetched slice)
        ready_indices = []
        data_list = []
        offsets = env.agent_offsets

        for i, planner in enumerate(self.planners):
            cur = offsets[i]
            nxt = offsets[i + 1]
            n_agents = nxt - cur
            prefetched = (
                all_x[cur:nxt], all_y[cur:nxt], all_h[cur:nxt],
                all_wid[cur:nxt], all_len[cur:nxt], n_agents, all_type[cur:nxt],
            )
            needs_prediction = planner.prepare_step(current_step, prefetched_state=prefetched)
            if needs_prediction:
                data = planner._build_hetero_data()
                if data is not None:
                    ready_indices.append(i)
                    data_list.append(data)

        # Phase 2: Chunked batched inference (with OOM-safe chunk halving on CUDA)
        if data_list:
            all_pred_traj = []
            all_pred_head = []
            chunk_size = self.inference_chunk_size
            is_cuda = isinstance(self.device, torch.device) and self.device.type == "cuda"
            if not is_cuda and isinstance(self.device, str):
                is_cuda = self.device.strip().lower().startswith("cuda")

            chunk_start = 0
            while chunk_start < len(data_list):
                chunk_end = min(chunk_start + chunk_size, len(data_list))
                chunk = data_list[chunk_start:chunk_end]
                actual_chunk = len(chunk)
                batch_data = None
                result = None
                try:
                    if actual_chunk == 1:
                        batch_data = chunk[0].to(self.device)
                    else:
                        batch_data = Batch.from_data_list(chunk).to(self.device)

                    with torch.no_grad():
                        repredict = self.planners[0].config.repredict_interval
                        result = self.model.inference(
                            batch_data,
                            greedy=self.greedy,
                            temperature=self.temperature,
                            max_steps=repredict,
                        )

                    pt = result["pred_traj"].cpu().numpy()
                    ph = result["pred_head"].cpu().numpy()
                    all_pred_traj.append(pt)
                    all_pred_head.append(ph)
                except torch.OutOfMemoryError:
                    batch_data = None
                    result = None
                    if is_cuda and torch.cuda.is_initialized():
                        torch.cuda.empty_cache()
                    if not is_cuda or actual_chunk <= 1:
                        raise
                    next_chunk = max(1, actual_chunk // 2)
                    if next_chunk >= 8:
                        next_chunk = (next_chunk // 8) * 8
                    log.warning(
                        "BatchSMARTController CUDA OOM at chunk_size=%d (actual_chunk=%d); retrying with chunk_size=%d",
                        chunk_size,
                        actual_chunk,
                        next_chunk,
                    )
                    chunk_size = next_chunk
                    self.inference_chunk_size = next_chunk
                    continue
                batch_data = None
                result = None
                chunk_start = chunk_end

            pred_traj = np.concatenate(all_pred_traj) if len(all_pred_traj) > 1 else all_pred_traj[0]
            pred_head = np.concatenate(all_pred_head) if len(all_pred_head) > 1 else all_pred_head[0]

            # Phase 3: Split results back to individual planners
            if len(data_list) == 1:
                self.planners[ready_indices[0]].inject_predictions(
                    pred_traj, pred_head, current_step)
            else:
                agent_counts = []
                for d in data_list:
                    n = d["agent"]["num_nodes"]
                    agent_counts.append(n if isinstance(n, int) else n.item())

                offset = 0
                for idx, count in zip(ready_indices, agent_counts):
                    self.planners[idx].inject_predictions(
                        pred_traj[offset:offset + count],
                        pred_head[offset:offset + count],
                        current_step,
                    )
                    offset += count

        # Phase 4: Convert predictions to actions (reusing pre-fetched global state)
        for i, planner in enumerate(self.planners):
            cur = offsets[i]
            nxt = offsets[i + 1]
            n_agents = nxt - cur
            agent_indices = np.arange(n_agents, dtype=np.int32)
            cur_positions = np.stack([all_x[cur:nxt], all_y[cur:nxt]], axis=-1)
            cur_headings = all_h[cur:nxt]
            # obs not available here; use history velocity as fallback
            cur_speeds = np.zeros(n_agents, dtype=np.float32)
            if obs is not None and obs.ndim >= 2:
                map_obs = obs[cur:nxt]
                cur_speeds = map_obs[:, 2] * 100.0
            map_actions = planner._positions_to_actions(
                agent_indices, current_step, cur_positions, cur_headings, cur_speeds)
            actions[cur:cur + n_agents] = map_actions[:n_agents]

        return actions


class _WavefrontSMARTAdapter:
    """Fused flat C++ batched execution for uniform SMARTPlanners in Evaluator wavefronts.

    Eliminates per-map Python loops, per-map HeteroData creation, and single-map model
    inference calls when evaluating SMARTPlanner across multi-map Evaluator wavefronts.
    Automatically falls back to per-planner ``plan()`` on step 0 if a custom user model
    rejects batched ``Batch`` inputs.
    """

    def __init__(self, batch_env, ego_planners, valid_slots, ego_action_indices):
        from pufferlib.hardware import resolve_batch_size

        self.batch_env = batch_env
        self.ego_planners = ego_planners
        self.valid_slots = list(valid_slots)
        self.ego_action_indices = np.asarray(ego_action_indices, dtype=np.int64)
        p0 = ego_planners[self.valid_slots[0]]
        self.model = p0.model
        self.device = p0.device
        self.config = p0.config
        self.motion_handles = p0._motion_handles
        self.chunk_size = resolve_batch_size(
            self.config.batch_size,
            workload="smart_inference",
            device=str(self.device),
        )

        B = int(batch_env.num_envs)
        total_agents = int(batch_env.num_agents)
        self.B = B
        self.total_agents = total_agents
        self.offsets = np.asarray(batch_env.agent_offsets, dtype=np.int64)
        self._offsets_t = torch.from_numpy(self.offsets)
        self._ego_idx_t = torch.from_numpy(self.ego_action_indices)
        self.max_steps = 200
        self._num_steps = 0
        self._pred_step = -1
        self._ego_pred_pos = None

        self._all_x = np.empty(total_agents, dtype=np.float32)
        self._all_y = np.empty(total_agents, dtype=np.float32)
        self._all_z = np.empty(total_agents, dtype=np.float32)
        self._all_h = np.empty(total_agents, dtype=np.float32)
        self._all_ids = np.empty(total_agents, dtype=np.int32)
        self._all_len = np.empty(total_agents, dtype=np.float32)
        self._all_wid = np.empty(total_agents, dtype=np.float32)
        self._all_type = np.empty(total_agents, dtype=np.int32)

        self._flat_hx = np.zeros((self.max_steps, total_agents), dtype=np.float32)
        self._flat_hy = np.zeros((self.max_steps, total_agents), dtype=np.float32)
        self._flat_hh = np.zeros((self.max_steps, total_agents), dtype=np.float32)
        self._flat_hvx = np.zeros((self.max_steps, total_agents), dtype=np.float32)
        self._flat_hvy = np.zeros((self.max_steps, total_agents), dtype=np.float32)
        self._flat_hvalid = np.zeros((self.max_steps, total_agents), dtype=bool)
        self._flat_width = np.zeros(total_agents, dtype=np.float32)
        self._flat_length = np.zeros(total_agents, dtype=np.float32)
        self._flat_atype = np.zeros(total_agents, dtype=np.int32)
        self._refresh_flat_tensor_views()

        # Pre-pack one master map slab for the entire wavefront (zero torch.cat on shrink)
        self._master_map_slab = _pack_master_map_slab(ego_planners)
        self._map_cache: dict = {}

    def _refresh_flat_tensor_views(self) -> None:
        self._flat_tensors = (
            torch.from_numpy(self._flat_hx),
            torch.from_numpy(self._flat_hy),
            torch.from_numpy(self._flat_hh),
            torch.from_numpy(self._flat_hvx),
            torch.from_numpy(self._flat_hvy),
            torch.from_numpy(self._flat_hvalid),
            torch.from_numpy(self._flat_width),
            torch.from_numpy(self._flat_length),
            torch.from_numpy(self._flat_atype),
        )

    @classmethod
    def try_create(cls, batch_env, ego_planners, valid_slots, ego_action_indices):
        if len(valid_slots) < 2 or Batch is not _ORIG_BATCH:
            return None
        if not hasattr(batch_env, "c_envs") or not hasattr(batch_env, "agent_offsets"):
            return None
        ops = _get_smart_cl_cpp_ops()
        fused_ops = _get_smart_cl_fused_ops()
        if any(op is None for op in ops) or any(op is None for op in fused_ops):
            return None
        p0 = ego_planners[valid_slots[0]]
        if type(p0) is not SMARTPlanner:
            return None
        cfg0 = p0.config
        if int(cfg0.num_historical_steps) < 2:
            return None
        mh0 = getattr(p0, "_motion_handles", None)
        if mh0 is None or any(h <= 0 for h in mh0):
            return None
        offsets = batch_env.agent_offsets
        for i in valid_slots:
            p = ego_planners[i]
            if type(p) is not SMARTPlanner:
                return None
            if p.map_data is None or "map_save" not in p.map_data or "token2pl_edge_index" not in p.map_data:
                return None
            n_i = int(offsets[i + 1]) - int(offsets[i])
            if n_i <= 0 or n_i > 128:
                return None
            if p.agent_idx != int(ego_action_indices[i]):
                return None
            c = p.config
            if (
                p.model is not p0.model
                or p.device != p0.device
                or p.map_codebook is not p0.map_codebook
                or getattr(p, "_motion_handles", None) != mh0
                or c.repredict_interval != cfg0.repredict_interval
                or c.num_historical_steps != cfg0.num_historical_steps
                or c.shift != cfg0.shift
                or c.dt != cfg0.dt
                or c.max_accel != cfg0.max_accel
                or c.greedy != cfg0.greedy
                or c.temperature != cfg0.temperature
            ):
                return None
        return cls(batch_env, ego_planners, valid_slots, ego_action_indices)

    def _build_map_slab(self, slots: list[int], nw: int) -> dict:
        key = tuple(slots)
        cached = self._map_cache.get(key)
        if cached is not None:
            return cached
        master = self._master_map_slab
        pt_ptr_all = master["pt_ptr"]
        K_c = len(slots)
        if K_c == 1:
            s0 = slots[0]
            md = self.ego_planners[s0].map_data
            slab = {
                "K": 1,
                "pt_starts": pt_ptr_all[s0:s0 + 1],
                "pt_ends": pt_ptr_all[s0 + 1:s0 + 2],
                "pt_token": md["pt_token"],
                "polygon_idx": md["token2pl_edge_index"][1],
            }
        elif all(slots[i] + 1 == slots[i + 1] for i in range(K_c - 1)):
            s0, s1 = slots[0], slots[-1] + 1
            p0 = int(pt_ptr_all[s0].item())
            p1 = int(pt_ptr_all[s1].item())
            pt_counts = master["pt_counts"][s0:s1]
            pt_ptr = pt_ptr_all[s0:s1 + 1] - p0
            pt_batch = torch.arange(K_c, dtype=torch.int64).repeat_interleave(pt_counts)
            counts_sub = master["pt_counts_list"][s0:s1]
            slab = {
                "K": K_c,
                "pt_starts": pt_ptr_all[s0:s1],
                "pt_ends": pt_ptr_all[s0 + 1:s1 + 1],
                "orientation": master["orientation"][p0:p1],
                "token_idx": master["token_idx"][p0:p1],
                "type": master["type"][p0:p1],
                "pl_type": master["pl_type"][p0:p1],
                "side": master["side"][p0:p1],
                "pt_valid_mask": master["pt_valid_mask"][p0:p1],
                "pt_pred_mask": master["pt_pred_mask"][p0:p1],
                "pt_target_mask": master["pt_target_mask"][p0:p1],
                "polygon_idx": master["polygon_idx"][p0:p1],
                "num_nodes": pt_counts,
                "batch": pt_batch,
                "ptr": pt_ptr,
                "max_nodes": max(counts_sub) if counts_sub else 0,
            }
        else:
            _, gather_map_op = _get_smart_cl_fused_ops()
            slots_t = torch.tensor(slots, dtype=torch.int64)
            pt_starts = pt_ptr_all.index_select(0, slots_t)
            pt_ends = pt_ptr_all.index_select(0, slots_t + 1)
            (
                o_orient, o_tok, o_type, o_pl_type, o_side,
                o_valid, o_pred, o_target, o_poly, pt_counts, pt_batch, pt_ptr,
            ) = gather_map_op(
                master["orientation"], master["token_idx"], master["type"],
                master["pl_type"], master["side"], master["pt_valid_mask"],
                master["pt_pred_mask"], master["pt_target_mask"], master["polygon_idx"],
                pt_starts, pt_ends, nw,
            )
            counts_sub = [master["pt_counts_list"][s] for s in slots]
            slab = {
                "K": K_c,
                "pt_starts": pt_starts,
                "pt_ends": pt_ends,
                "orientation": o_orient,
                "token_idx": o_tok,
                "type": o_type,
                "pl_type": o_pl_type,
                "side": o_side,
                "pt_valid_mask": o_valid,
                "pt_pred_mask": o_pred,
                "pt_target_mask": o_target,
                "polygon_idx": o_poly,
                "num_nodes": pt_counts,
                "batch": pt_batch,
                "ptr": pt_ptr,
                "max_nodes": max(counts_sub) if counts_sub else 0,
            }
        if len(self._map_cache) < 32:
            self._map_cache[key] = slab
        return slab

    def _ensure_flat_step_capacity(self, t_slot: int) -> None:
        if t_slot < self.max_steps:
            return
        new_cap = max(self.max_steps * 2, t_slot + 16)
        n_ag = self._flat_hx.shape[1]
        old_cap = self.max_steps
        new_hx = np.zeros((new_cap, n_ag), dtype=np.float32)
        new_hy = np.zeros((new_cap, n_ag), dtype=np.float32)
        new_hh = np.zeros((new_cap, n_ag), dtype=np.float32)
        new_hvx = np.zeros((new_cap, n_ag), dtype=np.float32)
        new_hvy = np.zeros((new_cap, n_ag), dtype=np.float32)
        new_hv = np.zeros((new_cap, n_ag), dtype=bool)
        new_hx[:old_cap] = self._flat_hx
        new_hy[:old_cap] = self._flat_hy
        new_hh[:old_cap] = self._flat_hh
        new_hvx[:old_cap] = self._flat_hvx
        new_hvy[:old_cap] = self._flat_hvy
        new_hv[:old_cap] = self._flat_hvalid
        self._flat_hx = new_hx
        self._flat_hy = new_hy
        self._flat_hh = new_hh
        self._flat_hvx = new_hvx
        self._flat_hvy = new_hvy
        self._flat_hvalid = new_hv
        self.max_steps = new_cap
        self._refresh_flat_tensor_views()

    def step(self, step_idx: int, active_mask: np.ndarray):
        """Compute ego actions for all active slots in one batched C++ pass.

        Returns ``(ego_actions, ok_slots, per_env_ms, failed_slots)`` or ``None`` if a custom
        model rejected batched ``Batch`` inference on step 0 (signaling fallback).
        """
        import time
        from pufferlib.ocean.drive import binding

        act_slots = [i for i in self.valid_slots if active_mask[i]]
        if not act_slots:
            return np.zeros((0, 2), dtype=np.float32), act_slots, 0.0, []

        t0 = time.perf_counter()
        binding.vec_get_global_agent_state(
            self.batch_env.c_envs,
            self._all_x, self._all_y, self._all_z, self._all_h,
            self._all_ids, self._all_len, self._all_wid, self._all_type,
        )

        cfg = self.config
        T_hist = int(cfg.num_historical_steps)
        T_future = 80
        shift = int(cfg.shift)
        repredict = int(cfg.repredict_interval)
        dt = float(cfg.dt)

        # Compute cur_speeds BEFORE appending live step (exact match to SMARTPlanner.plan)
        cur_speeds = np.zeros(self.total_agents, dtype=np.float32)
        if self._num_steps == 0:
            has_spd = hasattr(binding, "vec_get_active_agent_speeds")
            for i in self.valid_slots:
                a0 = int(self.offsets[i])
                a1 = int(self.offsets[i + 1])
                if has_spd:
                    binding.vec_get_active_agent_speeds(self.batch_env.c_envs, i, cur_speeds[a0:a1])
                else:
                    self.ego_planners[i]._bootstrap_speeds_from_state(cur_speeds[a0:a1], a1 - a0)
            # Vectorized backward-extrapolation for T_hist - 1 steps
            n_back = T_hist - 1
            if n_back > 0:
                self._ensure_flat_step_capacity(n_back + 1)
                vx_back = cur_speeds * np.cos(self._all_h)
                vy_back = cur_speeds * np.sin(self._all_h)
                w_ok = (self._all_wid > 0.0) & (self._all_len > 0.0)
                for t_idx in range(n_back):
                    dt_back = (n_back - t_idx) * dt
                    hx = (self._all_x - vx_back * dt_back).astype(np.float32)
                    hy = (self._all_y - vy_back * dt_back).astype(np.float32)
                    self._flat_hx[t_idx] = hx
                    self._flat_hy[t_idx] = hy
                    self._flat_hh[t_idx] = self._all_h
                    v_t = (hx > -9000.0) & (hy > -9000.0) & w_ok
                    self._flat_hvalid[t_idx] = v_t
                    if t_idx > 0:
                        dt_vel = dt if dt > 0.0 else 0.1
                        v_pair = v_t & self._flat_hvalid[t_idx - 1]
                        dx_b = hx - self._flat_hx[t_idx - 1]
                        dy_b = hy - self._flat_hy[t_idx - 1]
                        self._flat_hvx[t_idx] = np.where(v_pair, dx_b / dt_vel, 0.0)
                        self._flat_hvy[t_idx] = np.where(v_pair, dy_b / dt_vel, 0.0)
                self._flat_width[:] = self._all_wid
                self._flat_length[:] = self._all_len
                self._flat_atype[:] = self._all_type
                self._num_steps = n_back
        elif self._num_steps >= 2:
            t_last = self._num_steps - 1
            dx_s = self._flat_hx[t_last] - self._flat_hx[t_last - 1]
            dy_s = self._flat_hy[t_last] - self._flat_hy[t_last - 1]
            cur_speeds = np.sqrt(dx_s * dx_s + dy_s * dy_s) / dt

        # Append current live step (contiguous row writes)
        t_slot = self._num_steps
        self._ensure_flat_step_capacity(t_slot)
        self._flat_hx[t_slot] = self._all_x
        self._flat_hy[t_slot] = self._all_y
        self._flat_hh[t_slot] = self._all_h
        self._flat_width[:] = self._all_wid
        self._flat_length[:] = self._all_len
        self._flat_atype[:] = self._all_type
        v_now = (
            (self._all_x > -9000.0)
            & (self._all_y > -9000.0)
            & (self._all_wid > 0.0)
            & (self._all_len > 0.0)
        )
        self._flat_hvalid[t_slot] = v_now
        if t_slot > 0:
            dt_vel = dt if dt > 0.0 else 0.1
            v_pair = v_now & self._flat_hvalid[t_slot - 1]
            dx_v = self._all_x - self._flat_hx[t_slot - 1]
            dy_v = self._all_y - self._flat_hy[t_slot - 1]
            self._flat_hvx[t_slot] = np.where(v_pair, dx_v / dt_vel, 0.0)
            self._flat_hvy[t_slot] = np.where(v_pair, dy_v / dt_vel, 0.0)
        self._num_steps = t_slot + 1

        should_predict = (
            self._ego_pred_pos is None or (step_idx - self._pred_step) >= repredict
        ) and self._num_steps >= T_hist

        failed_in_step: list[int] = []
        if should_predict:
            fused_op, _ = _get_smart_cl_fused_ops()
            h_veh, h_ped, h_cyc = self.motion_handles
            hx_t, hy_t, hh_t, hvx_t, hvy_t, hm_t, hw_t, hl_t, ha_t = self._flat_tensors
            master = self._master_map_slab
            m_pt_pos = master["src_pos"]
            m_pt_traj = master["src_traj"]
            src_s = self._num_steps - T_hist
            is_cuda = isinstance(self.device, torch.device) and self.device.type == "cuda"
            if not is_cuda and isinstance(self.device, str):
                is_cuda = self.device.strip().lower().startswith("cuda")
            needs_dev_move = is_cuda or (str(self.device).strip().lower() != "cpu")

            if self._ego_pred_pos is not None:
                self._ego_pred_pos[np.asarray(act_slots, dtype=np.intp)] = -10000.0

            chunk_size = self.chunk_size
            pos_in_act = 0
            n_act = len(act_slots)
            single_retry_until = -1
            while pos_in_act < n_act:
                eff_chunk = 1 if pos_in_act < single_retry_until else chunk_size
                chunk_end = min(pos_in_act + eff_chunk, n_act)
                c_slots = act_slots[pos_in_act:chunk_end]
                actual_chunk = len(c_slots)
                nw = _get_smart_cl_workers(actual_chunk, max_workers=32, items_per_worker=1)

                if all(c_slots[i] + 1 == c_slots[i + 1] for i in range(actual_chunk - 1)):
                    s0, s1 = c_slots[0], c_slots[-1] + 1
                    ag_starts_t = self._offsets_t[s0:s1]
                    ag_ends_t = self._offsets_t[s0 + 1:s1 + 1]
                    ego_loc_t = self._ego_idx_t[s0:s1]
                else:
                    c_slots_t = torch.tensor(c_slots, dtype=torch.int64)
                    ag_starts_t = self._offsets_t.index_select(0, c_slots_t)
                    ag_ends_t = self._offsets_t.index_select(0, c_slots_t + 1)
                    ego_loc_t = self._ego_idx_t.index_select(0, c_slots_t)

                slab = self._build_map_slab(c_slots, nw)
                (
                    position, heading, velocity, valid_mask, agent_type, shape_t, category,
                    agent_valid_mask, token_pos, token_heading, token_idx,
                    agent_batch, batch_ptr, av_indices, center_pos_t, _acp, _vam,
                    c_pt_pos, c_pt_traj,
                ) = fused_op(
                    hx_t, hy_t, hh_t, hvx_t, hvy_t, hm_t, hw_t, hl_t, ha_t,
                    ag_starts_t, ag_ends_t, ego_loc_t,
                    src_s, T_hist, T_future, shift, h_veh, h_ped, h_cyc, 2.0,
                    m_pt_pos, m_pt_traj, slab["pt_starts"], slab["pt_ends"], nw,
                )

                M_tot = int(position.shape[0])
                if M_tot == 0:
                    pos_in_act = chunk_end
                    continue

                batch_data = None
                result = None
                try:
                    if actual_chunk == 1:
                        pt_src = slab["pt_token"]
                        pt_store = NodeStore({
                            "position": c_pt_pos,
                            "orientation": pt_src["orientation"],
                            "token_idx": pt_src["token_idx"],
                            "type": pt_src["type"],
                            "pl_type": pt_src["pl_type"],
                            "side": pt_src["side"],
                            "num_nodes": pt_src["num_nodes"],
                            "pt_valid_mask": pt_src["pt_valid_mask"],
                            "pt_pred_mask": pt_src["pt_pred_mask"],
                            "pt_target_mask": pt_src["pt_target_mask"],
                            "traj_pos": c_pt_traj,
                            "polygon_idx": slab["polygon_idx"],
                        })
                        ag_store = NodeStore({
                            "position": position,
                            "heading": heading,
                            "velocity": velocity,
                            "valid_mask": valid_mask,
                            "type": agent_type,
                            "shape": shape_t,
                            "category": category,
                            "num_nodes": M_tot,
                            "av_index": int(av_indices[0].item()),
                            "token_pos": token_pos,
                            "token_heading": token_heading,
                            "token_idx": token_idx,
                            "agent_valid_mask": agent_valid_mask,
                        })
                        batch_data = HeteroData({"agent": ag_store, "pt_token": pt_store})
                        if needs_dev_move:
                            batch_data = batch_data.to(self.device)
                    else:
                        ag_counts = batch_ptr[1:] - batch_ptr[:-1]
                        ag_store = NodeStore({
                            "position": position,
                            "heading": heading,
                            "velocity": velocity,
                            "valid_mask": valid_mask,
                            "type": agent_type,
                            "shape": shape_t,
                            "category": category,
                            "num_nodes": ag_counts,
                            "av_index": av_indices,
                            "token_pos": token_pos,
                            "token_heading": token_heading,
                            "token_idx": token_idx,
                            "agent_valid_mask": agent_valid_mask,
                            "batch": agent_batch,
                            "ptr": batch_ptr,
                        })
                        pt_store = NodeStore({
                            "position": c_pt_pos,
                            "orientation": slab["orientation"],
                            "token_idx": slab["token_idx"],
                            "type": slab["type"],
                            "pl_type": slab["pl_type"],
                            "side": slab["side"],
                            "num_nodes": slab["num_nodes"],
                            "pt_valid_mask": slab["pt_valid_mask"],
                            "pt_pred_mask": slab["pt_pred_mask"],
                            "pt_target_mask": slab["pt_target_mask"],
                            "traj_pos": c_pt_traj,
                            "polygon_idx": slab["polygon_idx"],
                            "batch": slab["batch"],
                            "ptr": slab["ptr"],
                        })
                        pt_ptr_c = slab["ptr"]
                        batch_data = Batch(
                            {"agent": ag_store, "pt_token": pt_store},
                            num_graphs=actual_chunk,
                            slice_dict={
                                "agent": {
                                    "position": batch_ptr,
                                    "heading": batch_ptr,
                                    "velocity": batch_ptr,
                                    "valid_mask": batch_ptr,
                                    "type": batch_ptr,
                                    "shape": batch_ptr,
                                    "category": batch_ptr,
                                    "token_pos": batch_ptr,
                                    "token_heading": batch_ptr,
                                    "token_idx": batch_ptr,
                                    "agent_valid_mask": batch_ptr,
                                },
                                "pt_token": {
                                    "position": pt_ptr_c,
                                    "orientation": pt_ptr_c,
                                    "token_idx": pt_ptr_c,
                                    "type": pt_ptr_c,
                                    "pl_type": pt_ptr_c,
                                    "side": pt_ptr_c,
                                    "pt_valid_mask": pt_ptr_c,
                                    "pt_pred_mask": pt_ptr_c,
                                    "pt_target_mask": pt_ptr_c,
                                    "traj_pos": pt_ptr_c,
                                    "polygon_idx": pt_ptr_c,
                                },
                            },
                            max_graph_nodes={
                                "agent": int(ag_counts.max().item()) if actual_chunk > 0 else 0,
                                "pt_token": slab["max_nodes"],
                            },
                        )
                        if needs_dev_move:
                            batch_data = batch_data.to(self.device)

                    with torch.no_grad():
                        result = self.model.inference(
                            batch_data,
                            greedy=cfg.greedy,
                            temperature=cfg.temperature,
                            max_steps=repredict,
                        )
                    num_generated = min(
                        math.ceil(repredict / shift) * shift,
                        int(result["pred_traj"].shape[1]),
                    )
                    ag_counts_np = (batch_ptr[1:] - batch_ptr[:-1]).numpy()
                    bptr_np = batch_ptr[:-1].numpy()
                    av_np = av_indices.numpy()
                    vam_np = _vam.numpy()
                    ego_loc_np = ego_loc_t.numpy()
                    valid_local = []
                    valid_ego_rows = []
                    for k_loc in range(actual_chunk):
                        cnt_k = int(ag_counts_np[k_loc])
                        av_k = int(av_np[k_loc])
                        if cnt_k > 0 and 0 <= av_k < cnt_k:
                            row_k = int(bptr_np[k_loc]) + av_k
                            if int(vam_np[row_k]) == int(ego_loc_np[k_loc]):
                                valid_local.append(k_loc)
                                valid_ego_rows.append(row_k)
                    if valid_ego_rows and num_generated > 0:
                        pt_ego = result["pred_traj"][valid_ego_rows, :num_generated].cpu().numpy()
                    else:
                        pt_ego = None
                except torch.OutOfMemoryError:
                    batch_data = None
                    result = None
                    if is_cuda and torch.cuda.is_initialized():
                        torch.cuda.empty_cache()
                    if not is_cuda or actual_chunk <= 1:
                        raise
                    next_chunk = max(1, actual_chunk // 2)
                    if next_chunk >= 8:
                        next_chunk = (next_chunk // 8) * 8
                    chunk_size = next_chunk
                    self.chunk_size = next_chunk
                    continue
                except Exception:
                    if step_idx == 0:
                        log.debug(
                            "Batched SMART wavefront inference rejected by model on step 0; "
                            "falling back to per-planner SMARTPlanner.plan()",
                            exc_info=True,
                        )
                        return None
                    if actual_chunk > 1:
                        # Isolate failing map(s) by retrying slots in this chunk individually
                        single_retry_until = max(single_retry_until, chunk_end)
                        continue
                    log.exception(
                        "SMART wavefront inference failed on slot %d at step %d",
                        c_slots[0],
                        step_idx,
                    )
                    failed_in_step.append(c_slots[0])
                    pos_in_act = chunk_end
                    continue

                batch_data = None
                result = None

                if num_generated > 0:
                    if self._ego_pred_pos is None or self._ego_pred_pos.shape != (self.B, num_generated, 2):
                        self._ego_pred_pos = np.full((self.B, num_generated, 2), -10000.0, dtype=np.float32)
                    if pt_ego is not None:
                        cp_np = center_pos_t.numpy()
                        vl_arr = np.asarray(valid_local, dtype=np.intp)
                        valid_slots_arr = np.asarray([c_slots[k_loc] for k_loc in valid_local], dtype=np.intp)
                        self._ego_pred_pos[valid_slots_arr] = pt_ego + cp_np[vl_arr, np.newaxis, :]
                pos_in_act = chunk_end

            self._pred_step = step_idx

        if failed_in_step:
            failed_set = set(failed_in_step)
            ok_slots = [i for i in act_slots if i not in failed_set]
        else:
            ok_slots = act_slots

        # Vectorized P-controller across all surviving active ego agents in one pass
        n_ok = len(ok_slots)
        ego_actions = np.zeros((n_ok, 2), dtype=np.float32)
        if self._ego_pred_pos is not None and self._ego_pred_pos.shape[1] > 0 and n_ok > 0:
            steps_since = step_idx - self._pred_step
            pred_idx = max(0, min(steps_since, self._ego_pred_pos.shape[1] - 1))
            act_arr = np.asarray(ok_slots, dtype=np.intp)
            ego_global = self.offsets[act_arr] + self.ego_action_indices[act_arr]
            cur_x = self._all_x[ego_global]
            cur_y = self._all_y[ego_global]
            cur_h = self._all_h[ego_global]
            cur_spd = cur_speeds[ego_global]
            tgt_x = self._ego_pred_pos[act_arr, pred_idx, 0]
            tgt_y = self._ego_pred_pos[act_arr, pred_idx, 1]
            dx = tgt_x - cur_x
            dy = tgt_y - cur_y
            dist = np.sqrt(dx * dx + dy * dy)
            ok = (tgt_x >= -9000.0) & (tgt_y >= -9000.0) & (dist >= 1e-4)
            if np.any(ok):
                adx = dx[ok]
                ady = dy[ok]
                adist = dist[ok]
                desired_heading = np.arctan2(ady, adx)
                heading_error = (desired_heading - cur_h[ok] + np.pi) % (2.0 * np.pi) - np.pi
                steering = np.clip(heading_error * 2.0, -1.0, 1.0)
                desired_speed = adist / dt
                required_accel = (desired_speed - cur_spd[ok]) / dt
                acceleration = np.clip(required_accel / cfg.max_accel, -1.0, 1.0)
                ego_actions[ok, 0] = acceleration
                ego_actions[ok, 1] = steering

        per_env_ms = (time.perf_counter() - t0) * 1000.0 / float(max(n_ok, 1))
        return ego_actions, ok_slots, per_env_ms, failed_in_step
