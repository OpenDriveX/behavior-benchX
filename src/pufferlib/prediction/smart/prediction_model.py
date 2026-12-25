# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Prediction model: SMART-based world model with 91 action tokens.

Main model that combines map + agent encoders and provides
training (teacher-forced) and inference (autoregressive) modes.

Opt-in HF ``kernels`` support is strictly limited to SMART training agent
cross-entropy loss:
- ``"torch"`` (default): PyTorch ``nn.CrossEntropyLoss`` (zero ``kernels`` import).
- ``"flash-attn-ops"``: ``kernels-community/flash-attn-ops@v1`` ``cross_entropy_loss``
  (1.63x-1.83x FP32 / 1.75x-1.98x BF16 speedup, avoids BF16 scalar loss quantization).
- ``"liger"``: ``kernels-community/liger-kernels@v4`` ``liger_fused_linear_cross_entropy``
  (VRAM-saver mode cutting head+CE peak VRAM by up to 85% FP32 / 78% BF16).

Never use HF ``kernels`` on SMART ``AttentionLayer`` ``LayerNorm`` or custom ``.cu`` kernels.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from pufferlib.prediction.map_tokenizer import load_map_codebook
from pufferlib.prediction.smart.graph_data import HeteroData
from pufferlib.prediction.smart.smart_decoder import SMARTDecoder
from pufferlib.prediction.trajectory_tokenizer import load_motion_codebook


log = logging.getLogger(__name__)

SMART_CE_BACKENDS: tuple[str, ...] = ("torch", "flash-attn-ops", "liger")
_CE_BACKEND_ALIASES: dict[str, str] = {
    "torch": "torch",
    "pytorch": "torch",
    "default": "torch",
    "flash-attn-ops": "flash-attn-ops",
    "flash_attn_ops": "flash-attn-ops",
    "fa-ops": "flash-attn-ops",
    "liger": "liger",
    "liger-kernels": "liger",
    "liger_kernels": "liger",
}
SMART_CE_KERNEL_REPOS: dict[str, tuple[str, int]] = {
    "flash-attn-ops": ("kernels-community/flash-attn-ops", 1),
    "liger": ("kernels-community/liger-kernels", 4),
}

_CE_KERNEL_CACHE: dict[tuple[str, str | None], Any] = {}
_WARNED_CE_FALLBACKS: set[tuple[str, str]] = set()


def normalize_ce_backend(backend: str | None) -> str:
    """Normalize and validate the SMART training cross-entropy backend name."""
    if backend is None or str(backend).strip() == "":
        return "torch"
    key = str(backend).strip().lower()
    if key not in _CE_BACKEND_ALIASES:
        raise ValueError(
            f"Unsupported SMART ce_backend={backend!r}; expected one of {SMART_CE_BACKENDS}."
        )
    return _CE_BACKEND_ALIASES[key]


def _parse_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off", ""):
        return False
    raise ValueError(f"Cannot parse boolean value: {value!r}")


def _warn_once(backend: str, reason: str) -> None:
    key = (backend, reason)
    if key not in _WARNED_CE_FALLBACKS:
        _WARNED_CE_FALLBACKS.add(key)
        log.warning(
            "SMART CE backend %r unavailable (%s); falling back to PyTorch nn.CrossEntropyLoss.",
            backend,
            reason,
        )


def _extract_ce_callable(backend: str, kernel_mod: Any) -> Any:
    if backend == "flash-attn-ops":
        fn = getattr(kernel_mod, "cross_entropy_loss", None)
        if not callable(fn):
            raise RuntimeError("Loaded flash-attn-ops kernel module has no callable 'cross_entropy_loss'.")
        return fn
    if backend == "liger":
        fn = getattr(kernel_mod, "liger_fused_linear_cross_entropy", None)
        if fn is None:
            layers = getattr(kernel_mod, "layers", None)
            fn = getattr(layers, "liger_fused_linear_cross_entropy", None) if layers is not None else None
        if not callable(fn):
            raise RuntimeError(
                "Loaded liger-kernels module has no callable 'liger_fused_linear_cross_entropy'."
            )
        return fn
    raise ValueError(f"No HF kernel callable for backend={backend!r}")


def load_smart_ce_kernel(
    backend: str,
    *,
    strict: bool = False,
    local_path: str | None = None,
) -> tuple[Any | None, str | None]:
    """Lazily load an opt-in HF ``kernels`` SMART CE callable, with graceful offline fallback.

    Returns:
        ``(callable_or_none, fallback_reason_or_none)``.
    """
    norm = normalize_ce_backend(backend)
    if norm == "torch":
        return None, None

    cache_key = (norm, str(local_path) if local_path else None)
    if cache_key in _CE_KERNEL_CACHE:
        return _CE_KERNEL_CACHE[cache_key], None

    try:
        import kernels as hf_kernels
    except ImportError as exc:
        reason = "optional dependency 'kernels' is not installed (install with `uv sync --extra kernels`)"
        if strict:
            raise ImportError(
                f"SMART ce_backend={norm!r} requested in strict mode, but {reason}."
            ) from exc
        _warn_once(norm, reason)
        return None, reason

    repo_id, version = SMART_CE_KERNEL_REPOS[norm]
    try:
        if local_path:
            local_dir = Path(local_path)
            pkg_name = repo_id.rsplit("/", 1)[-1].replace("-", "_")
            kernel_mod = hf_kernels.get_local_kernel(local_dir, pkg_name)
        else:
            kernel_mod = hf_kernels.get_kernel(repo_id, version=version)
        fn = _extract_ce_callable(norm, kernel_mod)
    except Exception as exc:
        reason = f"failed loading {repo_id}@v{version}: {type(exc).__name__}: {exc}"
        if strict:
            raise RuntimeError(
                f"SMART ce_backend={norm!r} requested in strict mode, but {reason}"
            ) from exc
        _warn_once(norm, reason)
        return None, reason

    _CE_KERNEL_CACHE[cache_key] = fn
    return fn, None


def _resolve_active_token_head(token_predict_head: nn.Module) -> nn.Module:
    """Resolve active ``MLPLayer`` inside an optional PEFT ``ModulesToSaveWrapper``."""
    if hasattr(token_predict_head, "modules_to_save") and hasattr(token_predict_head, "active_adapter"):
        active = token_predict_head.active_adapter
        if isinstance(active, (list, tuple)):
            active = active[0] if active else "default"
        if active in token_predict_head.modules_to_save:
            return token_predict_head.modules_to_save[active]
    return token_predict_head


class PredictionModel(nn.Module):

    def __init__(self, config: dict):
        super().__init__()
        self.config = config

        # Parse config values (may be strings from .ini files)
        def _int(key, default):
            v = config.get(key, default)
            return int(v) if v is not None else default

        def _float(key, default):
            v = config.get(key, default)
            return float(v) if v is not None else default

        # Load map token codebook
        map_token = load_map_codebook(config.get('map_token_path', None))

        # Load motion token codebook (2048 trajectory templates)
        motion_token_data = load_motion_codebook(
            config.get('motion_token_path', None))

        self.encoder = SMARTDecoder(
            input_dim=_int('input_dim', 2),
            hidden_dim=_int('hidden_dim', 128),
            num_historical_steps=_int('num_historical_steps', 11),
            pl2pl_radius=_float('pl2pl_radius', 10.0),
            time_span=_int('time_span', None),
            pl2a_radius=_float('pl2a_radius', 30.0),
            a2a_radius=_float('a2a_radius', 60.0),
            num_freq_bands=_int('num_freq_bands', 64),
            num_map_layers=_int('num_map_layers', 3),
            num_agent_layers=_int('num_agent_layers', 6),
            num_heads=_int('num_heads', 8),
            head_dim=_int('head_dim', 16),
            dropout=_float('dropout', 0.1),
            map_token=map_token,
            token_data=motion_token_data,
            num_actions=_int('num_actions', 2048),
            shift=_int('shift', 5),
            hist_drop_prob=_float('hist_drop_prob', 0.1),
            num_t_layers=_int('num_t_layers', None),
            num_pt2a_layers=_int('num_pt2a_layers', None),
            num_a2a_layers=_int('num_a2a_layers', None),
        )

        self.label_smoothing = _float('label_smoothing', 0.1)
        self.ce_backend = normalize_ce_backend(config.get('ce_backend', 'torch'))
        self.ce_kernel_strict = _parse_bool(config.get('ce_kernel_strict', False), default=False)
        local_path = config.get('ce_kernel_local_path', None)
        self.ce_kernel_local_path = str(local_path).strip() if local_path else None
        self._ce_kernel_override: Any | None = None
        self._last_ce_backend_used: str = "torch"
        self._last_ce_fallback_reason: str | None = None

        self.cls_loss = nn.CrossEntropyLoss(
            label_smoothing=self.label_smoothing)
        self.map_cls_loss = nn.CrossEntropyLoss(
            label_smoothing=self.label_smoothing)

    @property
    def num_historical_steps(self):
        return self.encoder.agent_encoder.num_historical_steps

    def _get_ce_kernel_fn(self, device: torch.device) -> tuple[Any | None, str | None]:
        """Resolve opt-in CE kernel callable for ``device`` (respecting strict vs fallback mode)."""
        if self.ce_backend == "torch":
            return None, None
        if self._ce_kernel_override is not None:
            return self._ce_kernel_override, None
        if device.type != "cuda":
            reason = f"CUDA device required for {self.ce_backend!r} (got {device.type!r})"
            if self.ce_kernel_strict:
                raise RuntimeError(
                    f"SMART ce_backend={self.ce_backend!r} requested in strict mode, but {reason}."
                )
            _warn_once(self.ce_backend, reason)
            return None, reason
        return load_smart_ce_kernel(
            self.ce_backend,
            strict=self.ce_kernel_strict,
            local_path=self.ce_kernel_local_path,
        )

    def _can_skip_token_head_for_liger(self, data: HeteroData) -> bool:
        if not self.training or self.ce_backend != "liger":
            return False
        device = data['agent']['token_pos'].device
        if self._ce_kernel_override is None and device.type != "cuda":
            return False
        head = _resolve_active_token_head(self.encoder.agent_encoder.token_predict_head)
        if not (hasattr(head, "mlp") and len(head.mlp) == 4 and type(head.mlp[3]) is nn.Linear):
            return False
        fn, _ = self._get_ce_kernel_fn(device)
        return fn is not None

    def forward(self, data: HeteroData) -> dict:
        """Training forward pass (teacher-forced).

        Returns dict with:
            'next_token_prob': (N, T, num_actions) action logits (or None when fused Liger CE skips materialization)
            'next_token_idx_gt': (N, T) GT action indices
            'next_token_eval_mask': (N, T) valid prediction mask
            'map_next_token_prob': map token predictions
            'map_next_token_idx_gt': map GT token indices
        """
        skip_head = self._can_skip_token_head_for_liger(data)
        return self.encoder(data, skip_token_head=skip_head)

    def inference(self, data: HeteroData, greedy: bool = False,
                  temperature: float = 1.0,
                  ego_condition: bool = False,
                  max_steps: int = 0) -> dict:
        """Autoregressive inference.

        Args:
            max_steps: If > 0, only predict this many future sim steps
                       (e.g. 10 → 2 token steps instead of 16).

        Returns dict with:
            'pred_traj': (N, T_future, 2) predicted positions
            'pred_head': (N, T_future) predicted headings
            'next_token_idx': (N, num_future_tokens) predicted token indices
            'gt': (N, T_future, 2) ground-truth positions
            'valid_mask': (N, T_future) validity mask
        """
        return self.encoder.inference(data, greedy=greedy, temperature=temperature,
                                      ego_condition=ego_condition, max_steps=max_steps)

    def get_token_logits(self, data: HeteroData):
        """Get raw logits for the next motion token (first future step).

        Returns:
            logits: (N, num_actions) raw logits
            eval_mask: (N,) valid agent mask
        """
        return self.encoder.get_token_logits(data)

    def _compute_agent_accuracy_chunked(
        self,
        hidden: torch.Tensor,
        lin: nn.Linear,
        targets: torch.Tensor,
        chunk_size: int = 4096,
    ) -> torch.Tensor:
        with torch.no_grad():
            n = hidden.shape[0]
            correct = hidden.new_zeros((), dtype=torch.float32)
            for start in range(0, n, chunk_size):
                end = min(start + chunk_size, n)
                logits_chunk = F.linear(hidden[start:end], lin.weight, lin.bias)
                correct += (logits_chunk.argmax(dim=-1) == targets[start:end]).float().sum()
            return correct / max(n, 1)

    def compute_loss(self, pred: dict) -> dict:
        """Compute training losses.

        Returns dict with:
            'loss': total loss
            'agent_cls_loss': agent action prediction loss
            'map_cls_loss': map token prediction loss
            'agent_accuracy': top-1 action prediction accuracy
        """
        mask = pred['next_token_eval_mask']
        agent_gt = pred['next_token_idx_gt'][mask]
        raw_prob = pred.get('next_token_prob', None)

        self._last_ce_backend_used = "torch"
        self._last_ce_fallback_reason = None

        if agent_gt.numel() > 0:
            if self.ce_backend == "liger":
                x_a = pred.get('x_a', None)
                head = _resolve_active_token_head(self.encoder.agent_encoder.token_predict_head)
                head_ok = hasattr(head, "mlp") and len(head.mlp) == 4 and type(head.mlp[3]) is nn.Linear
                if x_a is not None and head_ok:
                    liger_fn, reason = self._get_ce_kernel_fn(x_a.device)
                    if liger_fn is not None:
                        x_valid = x_a[mask]
                        h = head.mlp[2](head.mlp[1](head.mlp[0](x_valid)))
                        lin = head.mlp[3]
                        agent_cls_loss = liger_fn(
                            h,
                            lin.weight,
                            agent_gt,
                            bias=lin.bias,
                            label_smoothing=self.label_smoothing,
                            reduction="mean",
                        )
                        if raw_prob is not None:
                            agent_acc = (raw_prob[mask].argmax(dim=-1) == agent_gt).float().mean()
                        else:
                            agent_acc = self._compute_agent_accuracy_chunked(h, lin, agent_gt)
                        self._last_ce_backend_used = "liger"
                    else:
                        self._last_ce_fallback_reason = reason
                        agent_logits = raw_prob[mask] if raw_prob is not None else head(x_a[mask])
                        agent_cls_loss = self.cls_loss(agent_logits, agent_gt)
                        agent_acc = (agent_logits.argmax(dim=-1) == agent_gt).float().mean()
                else:
                    reason = "missing 'x_a' or non-standard token_predict_head for fused Liger CE"
                    if self.ce_kernel_strict:
                        raise RuntimeError(f"SMART ce_backend='liger' strict mode failed: {reason}.")
                    _warn_once("liger", reason)
                    self._last_ce_fallback_reason = reason
                    agent_logits = raw_prob[mask] if raw_prob is not None else head(x_a[mask])
                    agent_cls_loss = self.cls_loss(agent_logits, agent_gt)
                    agent_acc = (agent_logits.argmax(dim=-1) == agent_gt).float().mean()
            elif self.ce_backend == "flash-attn-ops":
                agent_logits = raw_prob[mask]
                fa_ops_fn, reason = self._get_ce_kernel_fn(agent_logits.device)
                if fa_ops_fn is not None:
                    per_row_loss = fa_ops_fn(
                        agent_logits,
                        agent_gt,
                        label_smoothing=self.label_smoothing,
                    )
                    if isinstance(per_row_loss, tuple):
                        per_row_loss = per_row_loss[0]
                    agent_cls_loss = per_row_loss.mean()
                    self._last_ce_backend_used = "flash-attn-ops"
                else:
                    self._last_ce_fallback_reason = reason
                    agent_cls_loss = self.cls_loss(agent_logits, agent_gt)
                agent_acc = (agent_logits.argmax(dim=-1) == agent_gt).float().mean()
            else:
                agent_logits = raw_prob[mask]
                agent_cls_loss = self.cls_loss(agent_logits, agent_gt)
                agent_acc = (agent_logits.argmax(dim=-1) == agent_gt).float().mean()
        else:
            agent_cls_loss = torch.tensor(0.0, device=mask.device)
            agent_acc = torch.tensor(0.0, device=mask.device)

        # Map token prediction loss
        map_logits = pred.get('map_next_token_prob', None)
        map_gt = pred.get('map_next_token_idx_gt', None)

        if map_logits is not None and map_logits.numel() > 0:
            map_cls_loss = self.map_cls_loss(map_logits, map_gt)
        else:
            map_cls_loss = torch.tensor(0.0, device=mask.device)

        # Only agent CE loss, matching original SMART (map encoder learns
        # through gradient flow via agent decoder cross-attention)
        loss = agent_cls_loss

        return {
            'loss': loss,
            'agent_cls_loss': agent_cls_loss,
            'map_cls_loss': map_cls_loss,
            'agent_accuracy': agent_acc,
        }
