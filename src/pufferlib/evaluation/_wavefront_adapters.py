# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Batched wavefront adapters for neural and external custom planners in Evaluator."""

from __future__ import annotations

import contextlib
import functools
import logging
import os
import sys
import time
from typing import Any, List, Optional

import numpy as np


log = logging.getLogger("evaluator")


@contextlib.contextmanager
def scoped_wavefront_torch_threads(c_workers: int):
    """Temporarily cap unconfigured PyTorch CPU threads when C worker threads are active.

    On high-core-count servers (e.g., 64–144 vCPUs), PyTorch defaults to using all
    physical cores for OpenMP intra-op parallelism. Alternating between a 64+ thread
    OpenMP spin-pool and Drive's parallel C pthread pool causes severe barrier/futex
    thrashing on small neural models. Restores the exact previous count on exit and
    never overrides explicit ``OMP_NUM_THREADS``.
    """
    if os.environ.get("OMP_NUM_THREADS", "").strip():
        yield
        return
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        yield
        return
    try:
        prev = int(torch_mod.get_num_threads())
    except Exception:
        yield
        return
    cap = 8 if c_workers <= 1 else 4
    if prev <= cap or (c_workers <= 1 and prev <= 16):
        yield
        return
    try:
        torch_mod.set_num_threads(cap)
        yield
    finally:
        try:
            torch_mod.set_num_threads(prev)
        except Exception:
            pass


def try_alloc_pinned_numpy(shape: tuple[int, ...], dtype: Any, want_pinned: bool) -> tuple[np.ndarray, Any]:
    """Allocate a pinned-memory-backed NumPy array only when CUDA is already initialized."""
    if want_pinned:
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None:
            try:
                if torch_mod.cuda.is_initialized():
                    dt_map = {
                        np.float32: torch_mod.float32,
                        np.float64: torch_mod.float64,
                        np.int32: torch_mod.int32,
                        np.uint8: torch_mod.uint8,
                    }
                    t_dt = dt_map.get(np.dtype(dtype).type)
                    if t_dt is not None:
                        buf = torch_mod.empty(shape, dtype=t_dt, pin_memory=True)
                        return buf.numpy(), buf
            except Exception:
                pass
    return np.empty(shape, dtype=dtype), None


def planner_targets_cuda(obj: Any) -> bool:
    """Return True if ``obj`` declares or owns a CUDA device/tensor (non-allocating)."""
    if obj is None:
        return False
    dev = getattr(obj, "device", None)
    if dev is not None and str(dev).strip().lower().startswith("cuda"):
        return True
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    for attr in ("model", "policy", "inner"):
        sub = getattr(obj, attr, None)
        if sub is None:
            continue
        sdev = getattr(sub, "device", None)
        if sdev is not None and str(sdev).strip().lower().startswith("cuda"):
            return True
        if isinstance(sub, torch_mod.nn.Module):
            try:
                p = next(sub.parameters(), None)
                if p is not None and p.is_cuda:
                    return True
            except Exception:
                pass
    return False


def unwrap_classic_obs_view(planner: Any) -> tuple[Any, Any]:
    """Return ``(inner_planner, wrapper_or_none)`` for ``ClassicObsView``."""
    from pufferlib.planning.adapters import ClassicObsView

    if isinstance(planner, ClassicObsView):
        return planner.inner, planner
    return planner, None


def extract_shareable_registry_spec(
    factory: Any, section: str
) -> Optional[tuple[dict, str, str, tuple[tuple[str, str], ...]]]:
    """Return ``(cfg, planner_type, weights_path, sub_sig)`` if ``factory`` is a shareable registry partial."""
    if not isinstance(factory, functools.partial):
        return None
    if factory.keywords or len(factory.args) != 1 or not isinstance(factory.args[0], dict):
        return None
    from pufferlib.planning.registry import (
        _CONDITIONED_VARIANTS,
        create_ego_planner,
        create_traffic_controller,
    )

    expected_fn = create_ego_planner if section == "planner" else create_traffic_controller
    if factory.func is not expected_fn:
        return None
    cfg = factory.args[0]
    sec = cfg.get(section)
    if not isinstance(sec, dict):
        return None
    p_type = sec.get("type")
    shareable_types = {"ppo", "world_model", "conditioned_paper", "smart"} | _CONDITIONED_VARIANTS
    if p_type not in shareable_types:
        return None
    sub = sec.get(p_type, {}) or {}
    weights_path = str(sub.get("weights_path", "") or "").strip()
    if not weights_path:
        return None
    sub_sig = tuple(
        (k, repr(sub.get(k)))
        for k in (
            "device",
            "input_size",
            "hidden_size",
            "policy_action_type",
            "policy_class_name",
            "transition_loss_coef",
            "reward_conditioning",
        )
        if k in sub
    )
    return cfg, str(p_type), weights_path, sub_sig


def _decode_builtin_policy_actions(
    p0: Any,
    action_logits: Any,
    torch_mod: Any,
) -> np.ndarray:
    """Decode PPOPlanner / WorldModelPlanner batched logits identically to ``plan()``."""
    cfg = p0.config
    if isinstance(action_logits, (list, tuple)):
        if len(action_logits) == 1:
            flat_idx = p0._sample_action_gpu(action_logits[0])
            accel_idx = flat_idx // p0._num_steer
            steer_idx = flat_idx % p0._num_steer
        else:
            accel_idx = p0._sample_action_gpu(action_logits[0])
            steer_idx = p0._sample_action_gpu(action_logits[1])
    elif hasattr(action_logits, "mean"):
        if cfg.stochastic and hasattr(action_logits, "sample"):
            temp = float(cfg.temperature)
            if temp <= 0.0:
                raise ValueError(f"temperature must be > 0 for stochastic sampling, got {temp}")
            if temp != 1.0 and hasattr(action_logits, "stddev"):
                act_cont = action_logits.mean + torch_mod.randn_like(action_logits.mean) * (
                    action_logits.stddev * temp
                )
            else:
                act_cont = action_logits.sample()
        else:
            act_cont = action_logits.mean
        return torch_mod.stack(
            [
                act_cont[:, 0].clamp(float(p0.action_lb[0]), float(p0.action_ub[0])),
                act_cont[:, 1].clamp(float(p0.action_lb[1]), float(p0.action_ub[1])),
            ],
            dim=-1,
        ).cpu().numpy().astype(np.float32, copy=False)
    else:
        flat_idx = p0._sample_action_gpu(action_logits)
        accel_idx = flat_idx // p0._num_steer
        steer_idx = flat_idx % p0._num_steer

    return torch_mod.stack(
        [p0._accel_lut[accel_idx], p0._steer_lut[steer_idx]], dim=-1
    ).cpu().numpy().astype(np.float32, copy=False)


def _is_uniform_builtin_policy(inners: List[Any]) -> Optional[str]:
    """Return ``'recurrent'`` or ``'conditioned_paper'`` if all planners share one built-in policy."""
    if len(inners) < 2:
        return None
    p0 = inners[0]
    t0 = type(p0)
    mod_name = getattr(t0, "__module__", "")
    cls_name = getattr(t0, "__name__", "")
    if mod_name == "pufferlib.planning.policy" and cls_name in ("PPOPlanner", "WorldModelPlanner"):
        kind = "recurrent"
    elif mod_name == "pufferlib.planning.conditioned_paper" and cls_name == "ConditionedPaperPlanner":
        kind = "conditioned_paper"
    else:
        return None

    cfg0 = p0.config
    pol0 = p0.policy
    dev0 = p0.device
    for p in inners[1:]:
        if type(p) is not t0:
            return None
        if p.policy is not pol0 or p.device != dev0:
            return None
        c = p.config
        if bool(getattr(c, "stochastic", False)) != bool(getattr(cfg0, "stochastic", False)):
            return None
        if float(getattr(c, "temperature", 1.0)) != float(getattr(cfg0, "temperature", 1.0)):
            return None
        if kind == "recurrent":
            if int(c.hidden_size) != int(cfg0.hidden_size):
                return None
            import torch

            if not (
                np.array_equal(p.action_lb, p0.action_lb)
                and np.array_equal(p.action_ub, p0.action_ub)
                and p._num_steer == p0._num_steer
                and torch.equal(p._accel_lut, p0._accel_lut)
                and torch.equal(p._steer_lut, p0._steer_lut)
            ):
                return None
        else:
            if bool(p._classic_mode) != bool(p0._classic_mode):
                return None
    return kind


class _DeviceObsStaging:
    """Reusable CPU/CUDA input tensor staging with event-synchronized pinned host buffer on CUDA."""

    def __init__(self, device: Any):
        self.device = device
        self.is_cuda = getattr(device, "type", "") == "cuda"
        self._pinned: Any = None
        self._dev_buf: Any = None
        self._h2d_event: Any = None
        self._h2d_pending: bool = False

    def to_tensor(self, arr: np.ndarray, torch_mod: Any) -> Any:
        arr_c = np.ascontiguousarray(arr, dtype=np.float32)
        if not self.is_cuda:
            return torch_mod.from_numpy(arr_c)
        n, d = arr_c.shape
        if self._h2d_pending and self._h2d_event is not None:
            self._h2d_event.synchronize()
            self._h2d_pending = False
        if self._pinned is None or self._pinned.shape[1] != d or self._pinned.shape[0] < n:
            cap = max(n, 1)
            self._pinned = torch_mod.empty((cap, d), dtype=torch_mod.float32, pin_memory=True)
            self._dev_buf = torch_mod.empty((cap, d), dtype=torch_mod.float32, device=self.device)
            self._h2d_event = torch_mod.cuda.Event()
        h_slice = self._pinned[:n]
        h_slice.copy_(torch_mod.from_numpy(arr_c))
        d_slice = self._dev_buf[:n]
        d_slice.copy_(h_slice, non_blocking=True)
        self._h2d_event.record(torch_mod.cuda.current_stream(d_slice.device))
        self._h2d_pending = True
        return d_slice


class WavefrontEgoPolicyAdapter:
    """Batched ego execution in Evaluator wavefronts for built-in and custom batch-obs policies."""

    def __init__(
        self,
        *,
        kind: str,
        B: int,
        p0: Any,
        classic_wrapper: Any,
        is_discrete: bool,
        converter: Any,
    ):
        self.kind = kind  # "recurrent", "conditioned_paper", "custom_batch_obs"
        self.B = B
        self.p0 = p0
        self.classic_wrapper = classic_wrapper
        self.is_discrete = is_discrete
        self.converter = converter
        self.device = getattr(p0, "device", None)
        self.uses_cuda = planner_targets_cuda(p0)
        self._staging = _DeviceObsStaging(self.device) if self.device is not None else None
        self._h_buf: Any = None
        self._c_buf: Any = None
        if kind == "recurrent":
            import torch

            h_dim = int(p0.config.hidden_size)
            self._h_buf = torch.zeros(B, h_dim, dtype=torch.float32, device=p0.device)
            self._c_buf = torch.zeros(B, h_dim, dtype=torch.float32, device=p0.device)
        self._out_buf = (
            np.zeros((B,), dtype=np.int32)
            if is_discrete
            else np.zeros((B, 2), dtype=np.float32)
        )

    @classmethod
    def try_create(
        cls,
        B: int,
        ego_planners: List[Any],
        valid_slots: List[int],
        *,
        is_discrete: bool,
        converter: Any,
        unshared_bytes_fn: Any,
    ) -> Optional["WavefrontEgoPolicyAdapter"]:
        if len(valid_slots) < 2:
            return None
        unwrapped = [unwrap_classic_obs_view(ego_planners[i]) for i in valid_slots]
        inners = [u[0] for u in unwrapped]
        wrappers = [u[1] for u in unwrapped]
        has_wrap = wrappers[0] is not None
        if any((w is not None) != has_wrap for w in wrappers):
            return None
        if any(not bool(getattr(p, "requires_observations", True)) for p in inners):
            return None

        builtin_kind = _is_uniform_builtin_policy(inners)
        if builtin_kind is not None:
            return cls(
                kind=builtin_kind,
                B=B,
                p0=inners[0],
                classic_wrapper=wrappers[0] if has_wrap else None,
                is_discrete=is_discrete,
                converter=converter,
            )

        p0 = inners[0]
        if bool(getattr(p0, "supports_batch_obs", False)):
            t0 = type(p0)
            ok = all(
                (p is p0)
                or (
                    type(p) is t0
                    and bool(getattr(p, "supports_batch_obs", False))
                    and unshared_bytes_fn(p0, p) == 0
                )
                for p in inners[1:]
            )
            if ok:
                return cls(
                    kind="custom_batch_obs",
                    B=B,
                    p0=p0,
                    classic_wrapper=wrappers[0] if has_wrap else None,
                    is_discrete=is_discrete,
                    converter=converter,
                )
        return None

    def step(
        self,
        step_idx: int,
        active_indices: List[int],
        ego_obs_buf: np.ndarray,
    ) -> Optional[tuple[np.ndarray, float]]:
        """Run one batched ego step; return ``(ego_actions_c, per_env_ms)`` or ``None`` to fallback."""
        k = len(active_indices)
        if k == 0:
            return self._out_buf, 0.0
        t0 = time.perf_counter()
        all_active = k == self.B
        obs_act = ego_obs_buf if all_active else ego_obs_buf[active_indices]
        if self.classic_wrapper is not None:
            obs_act = self.classic_wrapper._slice_to_classic(obs_act)

        if self.kind == "custom_batch_obs":
            try:
                raw_acts = self.p0.plan(current_step=step_idx, obs=obs_act, extract_trajectories=False)
                arr = np.asarray(raw_acts)
                if self.is_discrete:
                    if arr.ndim == 2 and arr.shape == (k, 2):
                        act_k = self.converter.to_index_batch(arr.astype(np.float32, copy=False))
                    elif k == 1 and arr.ndim == 1 and arr.shape == (2,):
                        act_k = self.converter.to_index_batch(arr.reshape(1, 2).astype(np.float32, copy=False))
                    elif arr.size == k:
                        act_k = arr.reshape(k).astype(np.int32, copy=False)
                    else:
                        return None
                else:
                    if arr.ndim != 2 or arr.shape != (k, 2):
                        return None
                    act_k = np.ascontiguousarray(arr, dtype=np.float32)
            except Exception:
                log.debug(
                    "Custom batch-obs ego plan() failed on step %d; falling back to per-slot",
                    step_idx,
                    exc_info=True,
                )
                return None
        else:
            import torch

            try:
                obs_t = self._staging.to_tensor(obs_act, torch)
                with torch.inference_mode():
                    if self.kind == "recurrent":
                        if all_active:
                            state = {"lstm_h": self._h_buf, "lstm_c": self._c_buf}
                            action_logits, _ = self.p0.policy.forward_eval(obs_t, state)
                            self._h_buf = state["lstm_h"]
                            self._c_buf = state["lstm_c"]
                        else:
                            idx_t = torch.tensor(active_indices, dtype=torch.long, device=self.p0.device)
                            state = {
                                "lstm_h": self._h_buf.index_select(0, idx_t),
                                "lstm_c": self._c_buf.index_select(0, idx_t),
                            }
                            action_logits, _ = self.p0.policy.forward_eval(obs_t, state)
                            self._h_buf.index_copy_(0, idx_t, state["lstm_h"])
                            self._c_buf.index_copy_(0, idx_t, state["lstm_c"])
                        cont_k = _decode_builtin_policy_actions(self.p0, action_logits, torch)
                    else:
                        actor_fn = getattr(self.p0.policy, "forward_actor_only", None)
                        if callable(actor_fn):
                            action = actor_fn(obs_t)
                        else:
                            action, _ = self.p0.policy(obs_t)
                        logits = action[0] if isinstance(action, (list, tuple)) else action
                        if self.p0.config.stochastic:
                            probs = torch.softmax(logits, dim=-1)
                            probs = torch.nan_to_num(probs, 1e-8, 1e-8, 1e-8)
                            idx = torch.multinomial(probs, num_samples=1, replacement=True).squeeze(-1)
                        else:
                            idx = torch.argmax(logits, dim=-1)
                        if not self.p0._classic_mode:
                            cont_k = torch.stack(
                                [self.p0._long_lut[idx], self.p0._lat_lut[idx]], dim=-1
                            ).cpu().numpy().astype(np.float32, copy=False)
                        else:
                            cont_k = self.p0._decode_classic_actions_np(idx.cpu().numpy(), obs_act)

                act_k = self.converter.to_index_batch(cont_k) if self.is_discrete else cont_k
            except Exception:
                log.debug(
                    "Built-in batched ego policy failed on step %d; falling back to per-slot",
                    step_idx,
                    exc_info=True,
                )
                return None

        if all_active:
            self._out_buf[:] = act_k
        else:
            self._out_buf[active_indices] = act_k
        per_env_ms = (time.perf_counter() - t0) * 1000.0 / float(k)
        return self._out_buf, per_env_ms

    def sync_state_to_planners(self, ego_planners: List[Any], active_indices: List[int]) -> None:
        """Copy per-slot recurrent hidden states back to individual planners on mid-episode fallback."""
        if self.kind != "recurrent" or self._h_buf is None or self._c_buf is None:
            return
        for i in active_indices:
            p = ego_planners[i]
            if p is None:
                continue
            inner, _ = unwrap_classic_obs_view(p)
            inner.lstm_h = self._h_buf[i : i + 1].clone()
            inner.lstm_c = self._c_buf[i : i + 1].clone()


class WavefrontTrafficPolicyAdapter:
    """Batched custom/neural traffic execution across active wavefront sub-envs."""

    def __init__(
        self,
        *,
        kind: str,
        p0: Any,
        classic_wrapper: Any,
        slot_spans: dict[int, tuple[int, int]],
        total_other: int,
        obs_dim: int,
        converter: Any = None,
    ):
        self.kind = kind  # "recurrent", "conditioned_paper", "custom_batch_obs"
        self.p0 = p0
        self.classic_wrapper = classic_wrapper
        self.slot_spans = slot_spans
        self.total_other = total_other
        self.converter = converter
        self.device = getattr(p0, "device", None)
        self._staging = _DeviceObsStaging(self.device) if self.device is not None else None
        self._obs_pack = np.empty((total_other, obs_dim), dtype=np.float32)
        self._h_buf: Any = None
        self._c_buf: Any = None
        if kind == "recurrent":
            import torch

            h_dim = int(p0.config.hidden_size)
            self._h_buf = torch.zeros(total_other, h_dim, dtype=torch.float32, device=p0.device)
            self._c_buf = torch.zeros(total_other, h_dim, dtype=torch.float32, device=p0.device)

    @classmethod
    def try_create(
        cls,
        other_planners: List[Any],
        other_selectors: List[Any],
        sub_views: List[Any],
        valid_slots: List[int],
        obs_dim: int,
        is_discrete: bool,
        unshared_bytes_fn: Any,
        converter: Any = None,
    ) -> Optional["WavefrontTrafficPolicyAdapter"]:
        if obs_dim <= 0:
            return None
        traf_slots = [i for i in valid_slots if other_selectors[i] is not None and other_planners[i] is not None]
        if len(traf_slots) < 2:
            return None
        unwrapped = [unwrap_classic_obs_view(other_planners[i]) for i in traf_slots]
        inners = [u[0] for u in unwrapped]
        wrappers = [u[1] for u in unwrapped]
        has_wrap = wrappers[0] is not None
        if any((w is not None) != has_wrap for w in wrappers):
            return None
        if any(not bool(getattr(p, "requires_observations", True)) for p in inners):
            return None

        builtin_kind = _is_uniform_builtin_policy(inners)
        if builtin_kind is not None and is_discrete and converter is None:
            return None
        kind: Optional[str] = builtin_kind
        if kind is None:
            p0 = inners[0]
            t0 = type(p0)
            all_opt_in = bool(getattr(p0, "supports_batch_obs", False)) and all(
                (p is p0)
                or (
                    type(p) is t0
                    and bool(getattr(p, "supports_batch_obs", False))
                    and unshared_bytes_fn(p0, p) == 0
                )
                for p in inners[1:]
            )
            if all_opt_in:
                kind = "custom_batch_obs"
        if kind is None:
            return None

        slot_spans: dict[int, tuple[int, int]] = {}
        cur = 0
        for i in traf_slots:
            n_other = sub_views[i].num_agents - 1
            slot_spans[i] = (cur, cur + n_other)
            cur += n_other
        if cur <= 0:
            return None

        return cls(
            kind=kind,
            p0=inners[0],
            classic_wrapper=wrappers[0] if has_wrap else None,
            slot_spans=slot_spans,
            total_other=cur,
            obs_dim=obs_dim,
            converter=converter,
        )

    def step(
        self,
        step_idx: int,
        active_indices: List[int],
        sub_views: List[Any],
        other_selectors: List[Any],
        is_discrete: bool,
        assign_fn: Any,
    ) -> bool:
        """Run one batched traffic step across active slots. Returns False to fallback on step 0."""
        active_traf = [i for i in active_indices if i in self.slot_spans]
        if not active_traf:
            return True

        pos = 0
        spans_local: list[tuple[int, int, int]] = []
        state_idx_parts: list[np.ndarray] = []
        all_other_active = True
        for i in active_traf:
            om = other_selectors[i]
            obs_i = sub_views[i].observations[om]
            m_i = int(obs_i.shape[0])
            self._obs_pack[pos : pos + m_i] = obs_i
            spans_local.append((i, pos, pos + m_i))
            if self.kind == "recurrent":
                s0, s1 = self.slot_spans[i]
                state_idx_parts.append(np.arange(s0, s1, dtype=np.int64))
            pos += m_i
        if pos != self.total_other:
            all_other_active = False

        obs_batch = self._obs_pack[:pos]
        if self.classic_wrapper is not None:
            obs_batch = self.classic_wrapper._slice_to_classic(obs_batch)

        if self.kind == "custom_batch_obs":
            try:
                raw_acts = self.p0.plan(current_step=step_idx, obs=obs_batch)
                arr = np.asarray(raw_acts)
                if is_discrete:
                    if arr.size == pos:
                        acts_all = arr.reshape(pos).astype(np.int32, copy=False)
                    elif arr.ndim == 2 and arr.shape == (pos, 2) and self.converter is not None:
                        acts_all = self.converter.to_index_batch(arr.astype(np.float32, copy=False))
                    elif pos == 1 and arr.ndim == 1 and arr.shape == (2,) and self.converter is not None:
                        acts_all = self.converter.to_index_batch(arr.reshape(1, 2).astype(np.float32, copy=False))
                    else:
                        return False
                else:
                    if arr.ndim != 2 or arr.shape[0] != pos:
                        return False
                    acts_all = arr
            except Exception:
                log.debug(
                    "Custom traffic plan() failed on combined wavefront batch at step %d; falling back",
                    step_idx,
                    exc_info=True,
                )
                return False
        else:
            import torch

            try:
                obs_t = self._staging.to_tensor(obs_batch, torch)
                with torch.inference_mode():
                    if self.kind == "recurrent":
                        if all_other_active:
                            state = {"lstm_h": self._h_buf, "lstm_c": self._c_buf}
                            action_logits, _ = self.p0.policy.forward_eval(obs_t, state)
                            self._h_buf = state["lstm_h"]
                            self._c_buf = state["lstm_c"]
                        else:
                            flat_idx = np.concatenate(state_idx_parts)
                            idx_t = torch.from_numpy(flat_idx).to(self.p0.device)
                            state = {
                                "lstm_h": self._h_buf.index_select(0, idx_t),
                                "lstm_c": self._c_buf.index_select(0, idx_t),
                            }
                            action_logits, _ = self.p0.policy.forward_eval(obs_t, state)
                            self._h_buf.index_copy_(0, idx_t, state["lstm_h"])
                            self._c_buf.index_copy_(0, idx_t, state["lstm_c"])
                        acts_all = _decode_builtin_policy_actions(self.p0, action_logits, torch)
                    else:
                        actor_fn = getattr(self.p0.policy, "forward_actor_only", None)
                        if callable(actor_fn):
                            action = actor_fn(obs_t)
                        else:
                            action, _ = self.p0.policy(obs_t)
                        logits = action[0] if isinstance(action, (list, tuple)) else action
                        if self.p0.config.stochastic:
                            probs = torch.softmax(logits, dim=-1)
                            probs = torch.nan_to_num(probs, 1e-8, 1e-8, 1e-8)
                            idx = torch.multinomial(probs, num_samples=1, replacement=True).squeeze(-1)
                        else:
                            idx = torch.argmax(logits, dim=-1)
                        if not self.p0._classic_mode:
                            acts_all = torch.stack(
                                [self.p0._long_lut[idx], self.p0._lat_lut[idx]], dim=-1
                            ).cpu().numpy().astype(np.float32, copy=False)
                        else:
                            acts_all = self.p0._decode_classic_actions_np(idx.cpu().numpy(), obs_batch)
                if is_discrete:
                    acts_all = self.converter.to_index_batch(acts_all)
            except Exception:
                log.debug(
                    "Built-in batched traffic policy failed on step %d; falling back to per-slot",
                    step_idx,
                    exc_info=True,
                )
                return False

        for i, p0_i, p1_i in spans_local:
            assign_fn(sub_views[i], other_selectors[i], acts_all[p0_i:p1_i], is_discrete)
        return True

    def sync_state_to_planners(self, other_planners: List[Any], active_indices: List[int]) -> None:
        """Copy per-slot recurrent hidden states back to individual traffic planners on fallback."""
        if self.kind != "recurrent" or self._h_buf is None or self._c_buf is None:
            return
        for i in active_indices:
            span = self.slot_spans.get(i)
            p = other_planners[i]
            if span is None or p is None:
                continue
            s0, s1 = span
            inner, _ = unwrap_classic_obs_view(p)
            inner.lstm_h = self._h_buf[s0:s1].clone()
            inner.lstm_c = self._c_buf[s0:s1].clone()
