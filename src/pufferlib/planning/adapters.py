# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Adapter wrappers for cross-dynamics planner interoperability.

When the env runs in classic dynamics with `emit_jerk_ego_obs=True` (so
DriveConditionedPaper can be mixed in), the ego obs has the 10-dim jerk
layout + 9 creward features. Classic-trained neural planners (PPO, SMART,
WorldModel) expect the legacy 7-dim ego layout with no creward appendix.

`ClassicObsView` slices the jerk-format obs back to the classic layout
before forwarding to the wrapped planner, and forwards all other
`BasePlanner` attributes/methods unchanged.

Layout mapping (per agent):
    jerk ego [0..5]  -> classic ego [0..5]   (goal_x, goal_y, speed, width,
                                              length, collision_state)
    jerk ego [9]     -> classic ego [6]      (respawn_flag)
    jerk ego [6..8]  -> dropped              (steering_angle, a_long, a_lat)
    partner + road   -> unchanged            (same sizes in both layouts)
    creward [9 tail] -> dropped
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np

from .base import BasePlanner, BatchPlanner


_JERK_EGO_DIM = 10
_CLASSIC_EGO_DIM = 7
_CREWARD_DIM = 9


class ClassicObsView(BasePlanner):
    """Wrap a classic-trained planner so it sees classic-layout obs when the
    env is emitting the jerk-layout (mixed-env case)."""

    def __init__(self, inner: BasePlanner, env):
        super().__init__(
            horizon=getattr(inner, "horizon", 1),
            action_dim=getattr(inner, "action_dim", 2),
            action_lb=getattr(inner, "action_lb", np.array([-1.0, -1.0], dtype=np.float32)),
            action_ub=getattr(inner, "action_ub", np.array([1.0, 1.0], dtype=np.float32)),
        )
        self.inner = inner
        self.env = env
        self.requires_observations = bool(getattr(inner, "requires_observations", True))
        self.supports_batch_obs = bool(getattr(inner, "supports_batch_obs", False))
        # Cached slice layout — derived from env dims.
        self._partner_dim = env.max_partner_objects * env.partner_features
        self._road_dim = env.max_road_objects * env.road_features
        # Whether the inner planner expects creward-less obs (True for all
        # classic-trained neural planners).

    # -- main dispatch ------------------------------------------------------

    def plan(self, current_step: int = 0, obs=None, extract_trajectories: bool = False, **kwargs):
        if obs is None:
            return self.inner.plan(current_step=current_step, obs=obs,
                                   extract_trajectories=extract_trajectories, **kwargs)
        classic_obs = self._slice_to_classic(obs)
        return self.inner.plan(current_step=current_step, obs=classic_obs,
                               extract_trajectories=extract_trajectories, **kwargs)

    def _slice_to_classic(self, obs: np.ndarray) -> np.ndarray:
        """Convert jerk-format obs (10-ego + partner + road + 9-creward) to
        classic-format (7-ego + partner + road)."""
        single = obs.ndim == 1
        obs2 = np.atleast_2d(obs)
        # Only slice if the obs has the jerk-ego layout. Detect by size:
        pr_dim = self._partner_dim + self._road_dim
        expected_jerk = _JERK_EGO_DIM + pr_dim
        if obs2.shape[1] < expected_jerk:
            # Already classic (no wrapping needed). Pass-through.
            return obs if single else obs2
        # ego [0..5] kept, [6..8] dropped, [9] mapped to classic [6], partner+road unchanged.
        out = np.empty((obs2.shape[0], _CLASSIC_EGO_DIM + pr_dim), dtype=obs.dtype)
        out[:, 0:6] = obs2[:, 0:6]
        out[:, 6] = obs2[:, 9]
        out[:, _CLASSIC_EGO_DIM:] = obs2[:, _JERK_EGO_DIM:expected_jerk]
        return out[0] if single else out

    # -- pass-through -------------------------------------------------------

    def plot(self, ax, state, axis_limits=None):
        return self.inner.plot(ax, state, axis_limits=axis_limits)

    def reset(self):
        return self.inner.reset()

    @property
    def population_size(self):
        return getattr(self.inner, "population_size", 1)

    @property
    def supports_trajectory_proposals(self):
        return getattr(self.inner, "supports_trajectory_proposals", False)

    # Forward everything else (last_logits, LSTM save/restore, etc.)
    def __getattr__(self, name):
        # Called only when the attribute isn't found on self — delegate to inner.
        inner = self.__dict__.get("inner", None)
        if inner is None:
            raise AttributeError(name)
        return getattr(inner, name)


def _select_nested_state(state: Any, idx_t: Any, batch_dim: int = 0) -> Any:
    """Gather along ``batch_dim`` across nested tensor/tuple/list/dict recurrent state."""
    import torch

    if state is None:
        return None
    if isinstance(state, torch.Tensor):
        return state.index_select(batch_dim, idx_t)
    if isinstance(state, tuple):
        return tuple(_select_nested_state(x, idx_t, batch_dim) for x in state)
    if isinstance(state, list):
        return [_select_nested_state(x, idx_t, batch_dim) for x in state]
    if isinstance(state, dict):
        return {k: _select_nested_state(v, idx_t, batch_dim) for k, v in state.items()}
    return state


def _state_structure_matches(dst: Any, cand: Any, active_k: int, batch_dim: int = 0) -> bool:
    """Return True iff ``cand`` matches ``dst``'s nested structure and non-batch tensor shapes."""
    import torch

    if dst is None:
        return cand is None
    if isinstance(dst, torch.Tensor):
        if not isinstance(cand, torch.Tensor) or cand.ndim != dst.ndim:
            return False
        bd = batch_dim if batch_dim >= 0 else dst.ndim + batch_dim
        if bd < 0 or bd >= dst.ndim:
            return False
        if cand.shape[bd] != active_k:
            return False
        return all(cand.shape[j] == dst.shape[j] for j in range(dst.ndim) if j != bd)
    if isinstance(dst, (tuple, list)):
        return (
            isinstance(cand, (tuple, list))
            and len(cand) == len(dst)
            and all(_state_structure_matches(d, c, active_k, batch_dim) for d, c in zip(dst, cand))
        )
    if isinstance(dst, dict):
        return (
            isinstance(cand, dict)
            and len(cand) == len(dst)
            and all(k in cand and _state_structure_matches(dst[k], cand[k], active_k, batch_dim) for k in dst)
        )
    return type(cand) is type(dst)


def _match_state_dtype(dst: Any, src: Any) -> Any:
    """Cast updated recurrent state leaves back to ``dst``'s dtype/device (e.g. under autocast)."""
    import torch

    if dst is None or src is None:
        return src
    if isinstance(dst, torch.Tensor) and isinstance(src, torch.Tensor):
        if src.dtype != dst.dtype or src.device != dst.device:
            return src.to(dtype=dst.dtype, device=dst.device)
        return src
    if isinstance(dst, tuple) and isinstance(src, (tuple, list)):
        return tuple(_match_state_dtype(d, s) for d, s in zip(dst, src))
    if isinstance(dst, list) and isinstance(src, (tuple, list)):
        return [_match_state_dtype(d, s) for d, s in zip(dst, src)]
    if isinstance(dst, dict) and isinstance(src, dict):
        return {k: _match_state_dtype(dst[k], src[k]) if k in src else dst[k] for k in dst}
    return src


def _scatter_nested_state(dst: Any, src: Any, idx_t: Any, batch_dim: int = 0) -> None:
    """Scatter updated active-slot slices back into persistent recurrent state in place."""
    import torch

    if dst is None or src is None:
        return
    if isinstance(dst, torch.Tensor) and isinstance(src, torch.Tensor):
        if src.dtype != dst.dtype or src.device != dst.device:
            src = src.to(dtype=dst.dtype, device=dst.device)
        dst.index_copy_(batch_dim, idx_t, src)
        return
    if isinstance(dst, (tuple, list)) and isinstance(src, (tuple, list)):
        for d, s in zip(dst, src):
            _scatter_nested_state(d, s, idx_t, batch_dim)
        return
    if isinstance(dst, dict) and isinstance(src, dict):
        for k in dst:
            if k in src:
                _scatter_nested_state(dst[k], src[k], idx_t, batch_dim)


class TorchPolicyBatchPlanner(BatchPlanner):
    """High-throughput drop-in ``BatchPlanner`` wrapper for external PyTorch models.

    Wraps any external ``torch.nn.Module`` or callable for ``Evaluator.run_batched(...)``
    with:
    - Active-slot compaction (only runs the model on active maps each step).
    - Reusable pinned-memory host staging + non-blocking H2D transfers on CUDA.
    - Zero-copy ``torch.from_numpy`` on CPU.
    - Optional per-slot recurrent state (``init_state_fn``) preserved across steps
      even as maps terminate asynchronously.
    - Optional ``obs_transform``, ``snapshot_transform``, ``action_transform``,
      and CUDA ``autocast_dtype``.

    Example::

        bp = TorchPolicyBatchPlanner(my_model, device="cuda")
        summary = evaluator.run_batched(map_ids, bp)
    """

    def __init__(
        self,
        model: Callable[..., Any],
        *,
        device: Any = None,
        action_type: str = "continuous",
        requires_observations: bool = True,
        requires_snapshots: Optional[bool] = None,
        obs_transform: Optional[Callable[[np.ndarray, np.ndarray, int], np.ndarray]] = None,
        snapshot_transform: Optional[Callable[[dict, np.ndarray, int], np.ndarray]] = None,
        action_transform: Optional[Callable[[Any], Any]] = None,
        init_state_fn: Optional[Callable[[int, Any], Any]] = None,
        state_batch_dim: int = 0,
        autocast_dtype: Any = None,
        clip_actions: Optional[tuple[float, float]] = None,
    ):
        import torch

        self.model = model
        if device is None:
            first_p = next(model.parameters(), None) if hasattr(model, "parameters") else None
            if first_p is None and hasattr(model, "buffers"):
                first_p = next(model.buffers(), None)
            self.device = first_p.device if first_p is not None else torch.device("cpu")
        else:
            self.device = torch.device(device)
        self.action_type = str(action_type)
        self.requires_observations = bool(requires_observations)
        self.requires_snapshots = (
            bool(not self.requires_observations)
            if requires_snapshots is None
            else bool(requires_snapshots)
        )
        self.obs_transform = obs_transform
        self.snapshot_transform = snapshot_transform
        self.action_transform = action_transform
        self.init_state_fn = init_state_fn
        self.state_batch_dim = int(state_batch_dim)
        self.autocast_dtype = autocast_dtype
        self.clip_actions = clip_actions

        self._hidden_state: Any = None
        self._pinned_in_bufs: Optional[list[Any]] = None
        self._pinned_in_events: Optional[list[Any]] = None
        self._pinned_in_used: list[bool] = [False, False]
        self._pinned_in_slot: int = 0
        self._dev_in: Any = None
        self._out_buf: Optional[np.ndarray] = None
        self._batch_size: int = 0
        self._roadgraphs: Any = None
        self._map_ids: list[int] = []
        self._ego_action_indices: Optional[np.ndarray] = None

    def reset_batch(self, env, map_ids: list[int], ego_action_indices: np.ndarray) -> None:
        self._sync_pinned_in()
        self._batch_size = len(map_ids)
        self._map_ids = list(map_ids)
        self._ego_action_indices = np.asarray(ego_action_indices, dtype=np.int32)
        if self.init_state_fn is not None:
            self._hidden_state = self.init_state_fn(self._batch_size, self.device)
        else:
            self._hidden_state = None
        if self.action_type == "discrete":
            self._out_buf = np.zeros((self._batch_size,), dtype=np.int32)
        else:
            self._out_buf = np.zeros((self._batch_size, 2), dtype=np.float32)

    def _to_device_tensor_nested(self, obj: Any) -> Any:
        import torch

        if isinstance(obj, torch.Tensor):
            return obj if obj.device == self.device else obj.to(self.device)
        if isinstance(obj, dict):
            return {k: self._to_device_tensor_nested(v) for k, v in obj.items()}
        if isinstance(obj, tuple):
            return tuple(self._to_device_tensor_nested(v) for v in obj)
        if isinstance(obj, list) and obj and isinstance(obj[0], (torch.Tensor, dict, np.ndarray)):
            return [self._to_device_tensor_nested(v) for v in obj]
        if isinstance(obj, np.ndarray):
            t = torch.from_numpy(np.ascontiguousarray(obj))
            if t.is_floating_point() and t.dtype != torch.float32:
                t = t.to(dtype=torch.float32)
            return t if self.device.type != "cuda" else t.to(self.device)
        return obj

    def _sync_pinned_in(self) -> None:
        if self._pinned_in_events is None:
            return
        for slot, ev in enumerate(self._pinned_in_events):
            if self._pinned_in_used[slot]:
                ev.synchronize()
                self._pinned_in_used[slot] = False

    def _to_device_tensor(self, arr: Any):
        import torch

        if isinstance(arr, torch.Tensor):
            return arr if arr.device == self.device else arr.to(self.device)
        if isinstance(arr, (dict, tuple)) or (
            isinstance(arr, list) and arr and isinstance(arr[0], (torch.Tensor, dict))
        ):
            return self._to_device_tensor_nested(arr)

        arr_c = np.ascontiguousarray(arr, dtype=np.float32)
        if self.device.type != "cuda":
            return torch.from_numpy(arr_c)
        shape = arr_c.shape
        if not shape:
            return torch.as_tensor(arr_c, dtype=torch.float32, device=self.device)
        if (
            self._pinned_in_bufs is None
            or self._pinned_in_bufs[0].shape[1:] != shape[1:]
            or self._pinned_in_bufs[0].shape[0] < shape[0]
        ):
            self._sync_pinned_in()
            cap_b = max(shape[0], self._batch_size, 1)
            self._pinned_in_bufs = [
                torch.empty((cap_b, *shape[1:]), dtype=torch.float32, pin_memory=True)
                for _ in range(2)
            ]
            self._pinned_in_events = [torch.cuda.Event() for _ in range(2)]
            self._pinned_in_used = [False, False]
            self._pinned_in_slot = 0
            self._dev_in = torch.empty((cap_b, *shape[1:]), dtype=torch.float32, device=self.device)
        slot = self._pinned_in_slot
        self._pinned_in_slot = 1 - slot
        if self._pinned_in_used[slot]:
            self._pinned_in_events[slot].synchronize()
            self._pinned_in_used[slot] = False
        host_slice = self._pinned_in_bufs[slot][: shape[0]]
        host_slice.copy_(torch.from_numpy(arr_c))
        dev_slice = self._dev_in[: shape[0]]
        dev_slice.copy_(host_slice, non_blocking=True)
        self._pinned_in_events[slot].record(torch.cuda.current_stream(dev_slice.device))
        self._pinned_in_used[slot] = True
        return dev_slice

    def plan_batch(
        self,
        current_step: int,
        active_mask: np.ndarray,
        obs: Optional[np.ndarray] = None,
        snapshots: Optional[dict] = None,
    ) -> np.ndarray:
        import contextlib
        import torch

        B = int(active_mask.shape[0])
        if self._out_buf is None or self._out_buf.shape[0] != B:
            self._out_buf = (
                np.zeros((B,), dtype=np.int32)
                if self.action_type == "discrete"
                else np.zeros((B, 2), dtype=np.float32)
            )
        out = self._out_buf
        active_idx = np.flatnonzero(active_mask)
        if active_idx.size == 0:
            return out

        k_active = int(active_idx.size)
        all_active = k_active == B
        if self.requires_observations:
            if obs is None:
                raise ValueError("TorchPolicyBatchPlanner requires obs when requires_observations=True")
            raw_in = obs if all_active else obs[active_idx]
            if self.obs_transform is not None:
                raw_in = self.obs_transform(raw_in, active_idx, current_step)
        else:
            if snapshots is None:
                raise ValueError("TorchPolicyBatchPlanner requires snapshots when requires_observations=False")
            if self.snapshot_transform is not None:
                raw_in = self.snapshot_transform(snapshots, active_idx, current_step)
            else:
                ego_i = self._ego_action_indices[active_idx] if self._ego_action_indices is not None else 0
                raw_in = snapshots["agents"][active_idx, ego_i, :]

        in_t = self._to_device_tensor(raw_in)
        amp_ctx = (
            torch.amp.autocast(device_type=self.device.type, dtype=self.autocast_dtype)
            if self.autocast_dtype is not None
            else contextlib.nullcontext()
        )
        with torch.inference_mode(), amp_ctx:
            if self._hidden_state is not None:
                if all_active:
                    raw_out = self.model(in_t, self._hidden_state)
                    if (
                        isinstance(raw_out, tuple)
                        and len(raw_out) == 2
                        and _state_structure_matches(
                            self._hidden_state, raw_out[1], k_active, self.state_batch_dim
                        )
                    ):
                        act_out, next_h = raw_out
                        self._hidden_state = _match_state_dtype(self._hidden_state, next_h)
                    elif isinstance(raw_out, tuple) and len(raw_out) >= 1:
                        act_out = raw_out[0]
                    else:
                        act_out = raw_out
                else:
                    idx_t = torch.as_tensor(active_idx, dtype=torch.long, device=self.device)
                    sub_h = _select_nested_state(self._hidden_state, idx_t, self.state_batch_dim)
                    raw_out = self.model(in_t, sub_h)
                    if (
                        isinstance(raw_out, tuple)
                        and len(raw_out) == 2
                        and _state_structure_matches(
                            self._hidden_state, raw_out[1], k_active, self.state_batch_dim
                        )
                    ):
                        act_out, next_h = raw_out
                        _scatter_nested_state(self._hidden_state, next_h, idx_t, self.state_batch_dim)
                    else:
                        act_out = raw_out[0] if (isinstance(raw_out, tuple) and len(raw_out) >= 1) else raw_out
                        _scatter_nested_state(self._hidden_state, sub_h, idx_t, self.state_batch_dim)
            else:
                act_out = self.model(in_t)
                if isinstance(act_out, tuple) and len(act_out) >= 1 and isinstance(act_out[0], torch.Tensor):
                    act_out = act_out[0]

            if self.action_transform is not None:
                act_out = self.action_transform(act_out)

            if isinstance(act_out, torch.Tensor):
                if self.action_type == "discrete":
                    if act_out.ndim >= 2 and act_out.shape[-1] > 1:
                        act_out = torch.argmax(act_out, dim=-1)
                    act_np = act_out.reshape(-1).to(dtype=torch.int32).cpu().numpy()
                else:
                    if self.clip_actions is not None:
                        act_out = act_out.clamp(float(self.clip_actions[0]), float(self.clip_actions[1]))
                    act_np = act_out.to(dtype=torch.float32).cpu().numpy()
            else:
                act_np = np.asarray(
                    act_out,
                    dtype=np.int32 if self.action_type == "discrete" else np.float32,
                )
                if self.action_type != "discrete" and self.clip_actions is not None:
                    act_np = np.clip(act_np, float(self.clip_actions[0]), float(self.clip_actions[1]))

        if all_active:
            out[:] = act_np.reshape(out.shape)
        else:
            out[active_idx] = act_np.reshape((k_active,) + out.shape[1:])
        return out

    def close_batch(self) -> None:
        self._sync_pinned_in()
        self._hidden_state = None
        self._roadgraphs = None
