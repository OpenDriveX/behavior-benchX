# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Training script for SMART-based prediction model (unified with HuggingFace Accelerate).

Supports three commands:
- warmup-cache: Pre-build dataset cache with multiprocessing
- pretrain: Supervised pretraining on Waymo .bin files
- finetune: Fine-tuning on policy-collected transitions (with opt-in [peft] LoRA/rsLoRA)

Usage:
    # 1. Build cache (recommended before training, uses 80 workers by default)
    python -m pufferlib.prediction.puffer_prediction warmup-cache --config config/prediction/smart.ini

    # 2. Train (single GPU)
    python -m pufferlib.prediction.puffer_prediction pretrain --config config/prediction/smart.ini

    # 3. Train (multi-GPU via accelerate launch or torchrun)
    accelerate launch --num_processes=8 -m pufferlib.prediction.puffer_prediction pretrain --config config/prediction/smart.ini
"""

from __future__ import annotations

import argparse
import configparser
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import matplotlib


matplotlib.use('Agg')  # non-interactive backend to avoid tkinter threading issues

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from pufferlib.prediction.dataset import create_dataloaders  # noqa: E402
from pufferlib.prediction.smart.peft_utils import (  # noqa: E402
    apply_smart_lora,
    assert_no_unmerged_peft_adapters,
    has_unmerged_peft_adapters,
    merge_and_unload_smart_model,
    validate_smart_peft_options,
)


def _create_model(model_cfg):
    """Create prediction model based on model_type in config."""
    model_type = model_cfg.get('model_type', 'smart')
    if model_type == 'simpl':
        from pufferlib.prediction.simpl.prediction_model import SIMPLPredictionModel
        return SIMPLPredictionModel(model_cfg)
    elif model_type == 'baseline':
        from pufferlib.prediction.baseline.prediction_model import BaselinePredictionModel
        return BaselinePredictionModel(model_cfg)
    else:
        from pufferlib.prediction.smart.prediction_model import PredictionModel
        return PredictionModel(model_cfg)


def _parse_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ('1', 'true', 'yes', 'on'):
        return True
    if text in ('0', 'false', 'no', 'off', ''):
        return False
    raise ValueError(f"Cannot parse boolean value: {value!r}")


def _import_accelerate():
    from accelerate import Accelerator, DistributedDataParallelKwargs
    from accelerate.state import AcceleratorState
    return Accelerator, DistributedDataParallelKwargs, AcceleratorState


def _resolve_mixed_precision(train_cfg: dict[str, Any], *, cpu: bool) -> str:
    """Resolve Accelerate mixed_precision ('no', 'bf16', 'fp16') from [train] config."""
    raw_mp = train_cfg.get('mixed_precision', None)
    if raw_mp is not None and str(raw_mp).strip() != '':
        norm = str(raw_mp).strip().lower()
        if norm in ('no', 'none', 'fp32', 'float32', 'false', '0'):
            mp = 'no'
        elif norm in ('bf16', 'bfloat16'):
            mp = 'bf16'
        elif norm in ('fp16', 'float16'):
            mp = 'fp16'
        else:
            raise ValueError(
                f"Unsupported mixed_precision={raw_mp!r}; expected one of 'no', 'bf16', 'fp16'."
            )
    else:
        use_amp = _parse_bool(train_cfg.get('use_amp', False), default=False)
        if not use_amp or cpu:
            mp = 'no'
        else:
            amp_dtype = str(train_cfg.get('amp_dtype', '')).strip().lower()
            if amp_dtype in ('fp16', 'float16'):
                mp = 'fp16'
            elif amp_dtype in ('bf16', 'bfloat16'):
                mp = 'bf16'
            else:
                mp = 'bf16' if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else 'fp16'

    if cpu and mp == 'fp16':
        return 'no'
    return mp


def build_prediction_accelerator(
    config: dict[str, Any],
    *,
    device: str | torch.device = 'cuda',
    mixed_precision: str | None = None,
    gradient_accumulation_steps: int | None = None,
):
    """Build a single ``accelerate.Accelerator`` for SMART prediction training.

    Notes:
    - Keeps ``log_with=None`` so the hardened rank-0 local Trackio writer remains the sole writer.
    - Keeps ``step_scheduler_with_optimizer=False`` for epoch-level ``LambdaLR``.
    - Keeps ``device_placement=True`` (SMART ``Batch.to()`` verified natively compatible).
    - Never uses meta-device empty weight initialization (SMART 1.23M is 2.08x slower under meta-init).
    """
    Accelerator, DistributedDataParallelKwargs, AcceleratorState = _import_accelerate()

    train_cfg = config.get('train', config)
    dev_str = str(device).strip().lower()
    want_cpu = dev_str == 'cpu' or (not torch.cuda.is_available())

    if mixed_precision is not None:
        want_mp = _resolve_mixed_precision({'mixed_precision': mixed_precision}, cpu=want_cpu)
    else:
        want_mp = _resolve_mixed_precision(train_cfg, cpu=want_cpu)

    grad_accum = (
        int(gradient_accumulation_steps)
        if gradient_accumulation_steps is not None
        else int(train_cfg.get('gradient_accumulation_steps', 1))
    )
    if grad_accum < 1:
        raise ValueError(f"gradient_accumulation_steps must be >= 1, got {grad_accum}")

    # In single-process runs (e.g. unit tests creating multiple trainers sequentially),
    # safely reset stale singleton AcceleratorState if device/precision changed.
    if not dist.is_initialized() and AcceleratorState._shared_state:
        cur_dev = AcceleratorState._shared_state.get('device')
        cur_cpu = (cur_dev is not None and getattr(cur_dev, 'type', None) == 'cpu')
        cur_mp = str(
            AcceleratorState._shared_state.get(
                '_mixed_precision',
                AcceleratorState._shared_state.get('mixed_precision', 'no'),
            )
        )
        if cur_cpu != want_cpu or cur_mp != want_mp:
            AcceleratorState._reset_state(True)

    kwargs_handlers = [DistributedDataParallelKwargs(find_unused_parameters=True)]
    return Accelerator(
        cpu=want_cpu,
        mixed_precision=want_mp,
        gradient_accumulation_steps=grad_accum,
        device_placement=True,
        step_scheduler_with_optimizer=False,
        kwargs_handlers=kwargs_handlers,
    )


def end_accelerator_training(accelerator) -> None:
    """Safely finish Accelerate training: always ``wait_for_everyone()`` BEFORE ``end_training()``.

    Accelerate v1.16 destroys the distributed process group inside ``end_training()``, so
    calling ``wait_for_everyone()`` afterwards raises ``ValueError``.
    """
    if accelerator is None:
        return
    accelerator.wait_for_everyone()
    accelerator.end_training()
    if not dist.is_initialized():
        _, _, AcceleratorState = _import_accelerate()
        if AcceleratorState._shared_state:
            AcceleratorState._reset_state(True)


# Road visualization colors and styles (matching viz.py)
ROAD_COLORS = {
    4: (0.83, 0.83, 0.83),   # Lane - light gray
    5: (0.31, 0.31, 0.31),   # Line - gray
    6: (0.0, 0.0, 0.0),      # Edge - black
    7: (1.0, 0.0, 0.0),      # Stop sign - red
}
ROAD_LW = {4: 1, 5: 1, 6: 2}
ROAD_LS = {4: '-', 5: '--', 6: '-'}

AGENT_COLORS = {
    0: np.array([65, 105, 225]) / 255,    # Vehicle - Royal Blue
    1: np.array([0, 200, 0]) / 255,       # Pedestrian - Green
    2: np.array([255, 0, 255]) / 255,     # Cyclist - Magenta
}
PRED_COLORS = ['#e6194b', '#f58231', '#911eb4', '#42d4f4', '#f032e6']


def _draw_box(ax, x, y, length, width, heading, color, alpha=0.7):
    """Draw an oriented bounding box with heading arrow."""
    c, s = np.cos(heading), np.sin(heading)
    u = np.array([c, s])
    ut = np.array([s, -c])
    pt = np.array([x, y])

    tl = pt + length / 2 * u - width / 2 * ut
    tr = pt + length / 2 * u + width / 2 * ut
    br = pt - length / 2 * u + width / 2 * ut
    bl = pt - length / 2 * u - width / 2 * ut

    ax.plot([tl[0], tr[0], br[0], bl[0], tl[0]],
            [tl[1], tr[1], br[1], bl[1], tl[1]],
            color=color, alpha=alpha, linewidth=1, zorder=4)

    # Heading arrow
    cl = pt - width / 2 * ut
    cr = pt + width / 2 * ut
    cf = pt + length / 2 * u
    ax.plot([cl[0], cf[0], cr[0]], [cl[1], cf[1], cr[1]],
            color=color, alpha=alpha, linewidth=1, zorder=4)


def setup_distributed():
    """Compatibility helper returning ``(rank, local_rank, world_size)`` via Accelerate state."""
    _, _, AcceleratorState = _import_accelerate()
    if AcceleratorState._shared_state:
        state = AcceleratorState()
        return state.process_index, state.local_process_index, state.num_processes
    if dist.is_initialized():
        rank = dist.get_rank()
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        world_size = dist.get_world_size()
        return rank, local_rank, world_size
    return 0, 0, 1


def cleanup_distributed(accelerator=None):
    """Compatibility cleanup helper guarding ``wait_for_everyone()`` before ``end_training()``."""
    if accelerator is not None:
        end_accelerator_training(accelerator)
        return
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def is_main_process(accelerator=None):
    """Check if this is the main process (rank 0)."""
    if accelerator is not None:
        return bool(accelerator.is_main_process)
    if dist.is_initialized():
        return dist.get_rank() == 0
    return True


def _resolve_finetune_peft_settings(
    finetune_cfg: dict[str, Any],
    args: Any = None,
) -> dict[str, Any]:
    """Parse and validate opt-in SMART PEFT settings from config + CLI args."""
    cli_peft = getattr(args, 'peft', None) if args is not None else None
    cfg_use_peft = _parse_bool(finetune_cfg.get('use_peft', False), default=False)
    cfg_method = str(finetune_cfg.get('peft_method', 'lora')).strip().lower()

    use_dora_cfg = _parse_bool(finetune_cfg.get('use_dora', False), default=False)
    use_dora_cli = bool(getattr(args, 'use_dora', False)) if args is not None else False
    use_dora = use_dora_cfg or use_dora_cli

    use_rslora_cfg = _parse_bool(finetune_cfg.get('use_rslora', False), default=False)
    use_rslora_cli = bool(getattr(args, 'use_rslora', False)) if args is not None else False

    if cli_peft is not None:
        method = str(cli_peft).strip().lower()
        enabled = method not in ('', 'none', 'false', '0')
    else:
        method = cfg_method
        enabled = cfg_use_peft or (method == 'dora')

    if use_dora:
        # Unconditionally validate & reject DoRA even if use_peft was not explicitly flipped.
        validate_smart_peft_options(use_dora=True, peft_method=method)

    lora_r = int(
        getattr(args, 'lora_r', None)
        if getattr(args, 'lora_r', None) is not None
        else finetune_cfg.get('lora_r', 8)
    )
    lora_alpha = int(
        getattr(args, 'lora_alpha', None)
        if getattr(args, 'lora_alpha', None) is not None
        else finetune_cfg.get('lora_alpha', 16)
    )
    lora_dropout = float(
        getattr(args, 'lora_dropout', None)
        if getattr(args, 'lora_dropout', None) is not None
        else finetune_cfg.get('lora_dropout', 0.0)
    )
    use_rslora = use_rslora_cfg or use_rslora_cli or (method == 'rslora')

    if enabled:
        validate_smart_peft_options(
            use_dora=use_dora,
            peft_method=method,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
        )

    return {
        'enabled': enabled,
        'peft_method': method if enabled else 'none',
        'r': lora_r,
        'lora_alpha': lora_alpha,
        'lora_dropout': lora_dropout,
        'use_rslora': use_rslora,
        'use_dora': False,
    }


def _init_rank0_trackio(
    *,
    accelerator,
    project: str,
    name: str,
    config: dict[str, Any],
    trackio_dir: str | None = None,
    fallback_dir: str | None = None,
):
    """Initialize a single hardened rank-0 local Trackio writer (no dual Accelerator tracker)."""
    if not accelerator.is_main_process:
        return None, None
    if accelerator.num_processes > 1:
        os.environ['TRACKIO_HANDLE_SIGTERM'] = '0'
    prev_state = None
    try:
        from pufferlib.tracking import init_trackio_local, restore_trackio_state, snapshot_trackio_state

        prev_state = snapshot_trackio_state()
        _, run, _ = init_trackio_local(
            project=project,
            name=name,
            config=config,
            resume='allow',
            trackio_dir=trackio_dir,
            fallback_dir=fallback_dir,
        )
        _setup_wandb_metrics(run)
        return run, prev_state
    except ImportError:
        if prev_state is not None:
            from pufferlib.tracking import restore_trackio_state

            restore_trackio_state(prev_state)
        print("trackio not installed, logging to stdout only")
        return None, None
    except Exception as exc:
        if prev_state is not None:
            from pufferlib.tracking import restore_trackio_state

            restore_trackio_state(prev_state)
        print(f"trackio init failed: {exc}, logging to stdout only")
        return None, None


def _finish_rank0_trackio(accelerator, wandb_run, prev_trackio_state) -> None:
    """Flush and close the rank-0 Trackio writer and restore pre-init ``TRACKIO_DIR`` state."""
    if not accelerator.is_main_process:
        return
    try:
        if wandb_run is not None:
            wandb_run.finish()
    finally:
        if prev_trackio_state is not None:
            from pufferlib.tracking import restore_trackio_state

            restore_trackio_state(prev_trackio_state)


class PufferPrediction:
    """Unified Accelerate-backed training manager for SMART / SIMPL / Baseline prediction models."""

    def __init__(self, config, model, train_loader, val_loader, device='cuda',
                 wandb_run=None, local_rank=0, accelerator=None):
        self.config = config
        self.wandb_run = wandb_run

        if accelerator is None:
            self.accelerator = build_prediction_accelerator(config, device=device)
            self._owns_accelerator = True
        else:
            self.accelerator = accelerator
            self._owns_accelerator = False

        self.device = self.accelerator.device
        self.local_rank = self.accelerator.local_process_index
        self.mixed_precision = str(self.accelerator.mixed_precision)
        self.gradient_accumulation_steps = int(self.accelerator.gradient_accumulation_steps)

        train_cfg = config.get('train', config)
        self.lr = float(train_cfg.get('learning_rate', 1e-3))
        self.max_grad_norm = float(train_cfg.get('max_grad_norm', 0.5))
        self.warmup_epochs = int(train_cfg.get('warmup_epochs', 5))
        self.checkpoint_interval = int(train_cfg.get('checkpoint_interval', 5))
        self.checkpoint_dir = train_cfg.get('checkpoint_dir',
                                            train_cfg.get('data_dir', 'experiments/prediction'))

        # Place model on target device prior to optimizer creation so CUDA fused-Adam check is exact
        model = model.to(self.device)

        self.weight_decay = float(train_cfg.get('weight_decay', 0.1))
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        if not trainable_params:
            trainable_params = list(model.parameters())
        use_fused = bool(trainable_params) and all(
            p.is_cuda and p.is_floating_point() for p in trainable_params)
        if self.weight_decay > 0:
            base_optimizer = torch.optim.AdamW(
                trainable_params, lr=self.lr, weight_decay=self.weight_decay,
                fused=True if use_fused else None)
        else:
            base_optimizer = torch.optim.Adam(
                trainable_params, lr=self.lr,
                fused=True if use_fused else None)

        # Precision metadata (preserves legacy attributes checked by equivalence tests)
        self.use_amp = (
            self.mixed_precision in ('fp16', 'bf16')
            or _parse_bool(train_cfg.get('use_amp', False), default=False)
        )
        self._amp_device = 'cuda' if self.device.type == 'cuda' else 'cpu'
        self._use_cuda_amp = (
            self.mixed_precision in ('fp16', 'bf16') and self._amp_device == 'cuda'
        )
        self.epoch = 0
        self.global_step = 0

        max_epochs = int(train_cfg.get('max_epochs', 100))
        warmup_steps = self.warmup_epochs
        total_steps = max_epochs
        decay_epoch = int(train_cfg.get('decay_epoch', 0))

        if decay_epoch > 0:
            # SIMPL polyline schedule: warmup 1e-4->1e-3, hold, decay to 1e-4
            init_lr = 1e-4
            peak_lr = self.lr
            final_lr = 1e-4
            init_ratio = init_lr / peak_lr
            final_ratio = final_lr / peak_lr

            def lr_lambda(current_step):
                if current_step < warmup_steps:
                    return init_ratio + (1.0 - init_ratio) * current_step / max(1, warmup_steps)
                elif current_step < decay_epoch:
                    return 1.0
                else:
                    progress = (current_step - decay_epoch) / max(1, total_steps - decay_epoch)
                    return 1.0 - (1.0 - final_ratio) * min(progress, 1.0)
        else:
            # SMART cosine schedule: linear warmup + cosine decay
            lr_min_ratio = float(train_cfg.get('lr_min_ratio', 0.01))

            def lr_lambda(current_step):
                if current_step + 1 < warmup_steps:
                    return float(current_step + 1) / float(max(1, warmup_steps))
                return max(lr_min_ratio, 0.5 * (1.0 + math.cos(
                    math.pi * (current_step - warmup_steps)
                    / float(max(1, total_steps - warmup_steps)))))

        base_scheduler = torch.optim.lr_scheduler.LambdaLR(
            base_optimizer, lr_lambda=lr_lambda)

        # Prepare model, optimizer, scheduler, and DataLoader objects via single Accelerator
        prepare_items: list[Any] = [model, base_optimizer, base_scheduler]
        self._train_loader_prepared = isinstance(train_loader, DataLoader)
        self._val_loader_prepared = isinstance(val_loader, DataLoader)
        if self._train_loader_prepared:
            prepare_items.append(train_loader)
        if self._val_loader_prepared:
            prepare_items.append(val_loader)

        prepared = self.accelerator.prepare(*prepare_items)
        self.model = prepared[0]
        self._accel_optimizer = prepared[1]
        self.scheduler = prepared[2]
        # Expose underlying torch.optim Optimizer while sharing exact state with AcceleratedOptimizer
        self.optimizer = getattr(self._accel_optimizer, 'optimizer', self._accel_optimizer)
        idx = 3
        if self._train_loader_prepared:
            self.train_loader = prepared[idx]
            idx += 1
        else:
            self.train_loader = train_loader
        if self._val_loader_prepared:
            self.val_loader = prepared[idx]
        else:
            self.val_loader = val_loader

        self.raw_model = self.accelerator.unwrap_model(self.model)
        self.scaler = getattr(self.accelerator, 'scaler', None)

    def _trainable_model_params(self) -> list[torch.nn.Parameter]:
        params = [p for p in self.model.parameters() if p.requires_grad]
        return params if params else list(self.model.parameters())

    def _move_batch_to_device(self, batch):
        if hasattr(batch, 'to'):
            return batch.to(self.device, non_blocking=(self.device.type == 'cuda'))
        return batch

    def _all_ranks_finite(self, loss: torch.Tensor) -> bool:
        """Synchronize loss finiteness across DDP ranks to prevent single-rank NaN-skip deadlocks."""
        local_ok = 1 if bool(torch.isfinite(loss).all().item()) else 0
        if self.accelerator.num_processes > 1:
            flag = torch.tensor(local_ok, device=self.device, dtype=torch.int32)
            total_ok = int(self.accelerator.reduce(flag, reduction='sum').item())
            return total_ok == self.accelerator.num_processes
        return bool(local_ok)

    def _get_eval_model(self) -> torch.nn.Module:
        """Return an eval-safe model with mandatory ``merge_and_unload()`` if PEFT LoRA is active."""
        if has_unmerged_peft_adapters(self.raw_model):
            return merge_and_unload_smart_model(self.raw_model, inplace=False).eval()
        return self.raw_model

    def train_epoch(self) -> dict:
        """Run one training epoch via ``Accelerator.accumulate`` + ``autocast`` + ``backward``."""
        self.model.train()
        self._accel_optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        total_agent_loss = 0.0
        total_map_loss = 0.0
        total_acc = 0.0
        num_batches = 0
        total_batches = len(self.train_loader)
        nan_batches = 0

        if hasattr(self.train_loader, 'set_epoch'):
            self.train_loader.set_epoch(self.epoch)
        elif hasattr(getattr(self.train_loader, 'sampler', None), 'set_epoch'):
            self.train_loader.sampler.set_epoch(self.epoch)

        _t_epoch = time.perf_counter()
        _t_last_log = _t_epoch

        for batch in self.train_loader:
            if not self._train_loader_prepared:
                batch = self._move_batch_to_device(batch)

            with self.accelerator.accumulate(self.model):
                with self.accelerator.autocast():
                    pred = self.model(batch)
                    losses = self.raw_model.compute_loss(pred)
                    loss = losses['loss']

                # Synchronized NaN/Inf check across all ranks (prevents DDP deadlock)
                if not self._all_ranks_finite(loss):
                    nan_batches += 1
                    base_opt = getattr(self._accel_optimizer, 'optimizer', self._accel_optimizer)
                    base_opt.zero_grad(set_to_none=True)
                    self.model.zero_grad(set_to_none=True)
                    continue

                self.accelerator.backward(loss)
                if self.accelerator.sync_gradients and self.max_grad_norm > 0:
                    self.accelerator.clip_grad_norm_(
                        self._trainable_model_params(), self.max_grad_norm)
                self._accel_optimizer.step()
                self._accel_optimizer.zero_grad(set_to_none=True)

            loss_val = float(loss.detach().item())
            agent_loss_val = float(losses['agent_cls_loss'].detach().item())
            map_loss_val = float(losses['map_cls_loss'].detach().item())
            acc_val = float(losses['agent_accuracy'].detach().item())

            total_loss += loss_val
            total_agent_loss += agent_loss_val
            total_map_loss += map_loss_val
            total_acc += acc_val
            num_batches += 1
            self.global_step += 1

            if self.accelerator.is_main_process and self.wandb_run and num_batches % 100 == 0:
                self.wandb_run.log({
                    'train/loss_step': loss_val,
                    'train/agent_loss_step': agent_loss_val,
                    'train/accuracy_step': acc_val,
                    'global_step': self.global_step,
                })

            # Progress bar
            _t_now = time.perf_counter()
            if self.accelerator.is_main_process and _t_now - _t_last_log >= 30:
                _elapsed = _t_now - _t_epoch
                _pct = 100 * num_batches / max(total_batches, 1)
                _steps_per_sec = num_batches / max(_elapsed, 1e-9)
                _eta = (_elapsed / num_batches) * max(total_batches - num_batches, 0)
                _avg_loss = total_loss / num_batches
                _avg_acc = total_acc / num_batches
                _ds = getattr(self.train_loader, 'dataset', None)
                _cache_info = ""
                if _ds is not None and hasattr(_ds, 'cache_hits'):
                    _total_access = _ds.cache_hits + _ds.cache_misses
                    if _total_access > 0:
                        _hit_rate = 100 * _ds.cache_hits / _total_access
                        _cache_info = f" | cache: {_hit_rate:.0f}%"
                print(f"\r  Epoch {self.epoch} [{num_batches}/{total_batches} "
                      f"({_pct:.0f}%)] {_steps_per_sec:.1f} it/s | "
                      f"loss={_avg_loss:.4f} acc={_avg_acc:.4f} | "
                      f"ETA: {_eta/60:.0f}min{_cache_info}",
                      end="", flush=True)
                _t_last_log = _t_now

        if self.accelerator.is_main_process:
            _elapsed = max(time.perf_counter() - _t_epoch, 1e-9)
            _ds = getattr(self.train_loader, 'dataset', None)
            _cache_info = ""
            if _ds is not None and hasattr(_ds, 'cache_hits'):
                _total_access = _ds.cache_hits + _ds.cache_misses
                if _total_access > 0:
                    _hit_rate = 100 * _ds.cache_hits / _total_access
                    _cache_info = (f" | cache: {_ds.cache_hits}/{_total_access}"
                                   f" ({_hit_rate:.0f}% hit)")
            print(f"\r  Epoch {self.epoch} done: {num_batches} batches "
                  f"in {_elapsed/60:.1f}min "
                  f"({num_batches/_elapsed:.1f} it/s){_cache_info}")

        if nan_batches > 0 and self.accelerator.is_main_process:
            print(f"  Warning: {nan_batches} NaN batches skipped")

        metrics = {
            'train_loss': total_loss / max(num_batches, 1),
            'train_agent_loss': total_agent_loss / max(num_batches, 1),
            'train_map_loss': total_map_loss / max(num_batches, 1),
            'train_accuracy': total_acc / max(num_batches, 1),
            'nan_batches': nan_batches,
        }
        self.epoch += 1
        return metrics

    @torch.no_grad()
    def validate(self) -> dict:
        """Run validation (teacher-forced loss + accuracy)."""
        eval_model = self._get_eval_model()
        eval_model.eval()
        total_loss = 0.0
        total_acc = 0.0
        num_batches = 0
        total_batches = len(self.val_loader)

        _t_start = time.perf_counter()
        _t_last_log = _t_start

        for batch in self.val_loader:
            if not self._val_loader_prepared:
                batch = self._move_batch_to_device(batch)
            with self.accelerator.autocast():
                pred = eval_model(batch)
                losses = eval_model.compute_loss(pred)

            total_loss += float(losses['loss'].detach().item())
            total_acc += float(losses['agent_accuracy'].detach().item())
            num_batches += 1

            _t_now = time.perf_counter()
            if self.accelerator.is_main_process and _t_now - _t_last_log >= 30:
                _pct = 100 * num_batches / max(total_batches, 1)
                _steps_per_sec = num_batches / max(_t_now - _t_start, 1e-9)
                _eta = ((_t_now - _t_start) / num_batches) * max(total_batches - num_batches, 0)
                print(f"\r  Val [{num_batches}/{total_batches} ({_pct:.0f}%)] "
                      f"{_steps_per_sec:.1f} it/s | ETA: {_eta/60:.0f}min",
                      end="", flush=True)
                _t_last_log = _t_now

        if self.accelerator.num_processes > 1 and self._val_loader_prepared:
            stats = torch.tensor(
                [total_loss, total_acc, float(num_batches)],
                device=self.device,
                dtype=torch.float64,
            )
            stats = self.accelerator.reduce(stats, reduction='sum')
            denom = max(float(stats[2].item()), 1.0)
            avg_loss = float(stats[0].item()) / denom
            avg_acc = float(stats[1].item()) / denom
        else:
            avg_loss = total_loss / max(num_batches, 1)
            avg_acc = total_acc / max(num_batches, 1)

        if self.accelerator.is_main_process and total_batches > 0:
            _elapsed = max(time.perf_counter() - _t_start, 1e-9)
            print(f"\r  Val done: {num_batches} batches in "
                  f"{_elapsed/60:.1f}min ({num_batches/_elapsed:.1f} it/s)")

        return {
            'val_loss': avg_loss,
            'val_accuracy': avg_acc,
        }

    @torch.no_grad()
    def compute_trajectory_metrics(self, loader, max_batches=None, ks=(1, 5)) -> dict:
        """Compute minADE/minFDE for k=1,5 via autoregressive rollout."""
        eval_model = self._get_eval_model()
        eval_model.eval()
        max_k = max(ks)
        ade_sums = {k: 0.0 for k in ks}
        fde_sums = {k: 0.0 for k in ks}
        total_agents = 0

        for batch_idx, batch in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            batch = self._move_batch_to_device(batch)

            # Run max_k rollouts (first greedy, rest sampled)
            all_preds = []
            for sample_i in range(max_k):
                with self.accelerator.autocast():
                    result = eval_model.inference(
                        batch, greedy=(sample_i == 0))
                all_preds.append(result['pred_traj'])

            gt = result['gt']              # (N, T, 2)
            valid = result['valid_mask']   # (N, T)
            preds_stack = torch.stack(all_preds, dim=0)  # (max_k, N, T, 2)

            # Vectorized metric computation (no per-agent loop)
            has_valid = valid.any(dim=1)  # (N,)
            if not has_valid.any():
                continue

            num_valid_per_agent = valid.float().sum(dim=1).clamp(min=1)  # (N,)
            last_valid_idx = (valid.float() * torch.arange(
                valid.shape[1], device=valid.device).unsqueeze(0)
            ).max(dim=1).indices  # (N,)

            # Displacement errors: (max_k, N, T)
            disps = torch.linalg.vector_norm(
                preds_stack - gt.unsqueeze(0), ord=2, dim=-1)
            disps = disps * valid.unsqueeze(0).float()

            # ADE per sample per agent: (max_k, N)
            ade_per_sample = disps.sum(dim=-1) / num_valid_per_agent.unsqueeze(0)
            # FDE per sample per agent: (max_k, N)
            fde_per_sample = disps[:, torch.arange(gt.shape[0], device=disps.device), last_valid_idx]

            for k in ks:
                min_ade = ade_per_sample[:k].min(dim=0).values  # (N,)
                min_fde = fde_per_sample[:k].min(dim=0).values  # (N,)
                ade_sums[k] += min_ade[has_valid].sum().item()
                fde_sums[k] += min_fde[has_valid].sum().item()

            total_agents += has_valid.sum().item()

        n = max(total_agents, 1)
        metrics = {}
        for k in ks:
            metrics[f'minADE_{k}'] = ade_sums[k] / n
            metrics[f'minFDE_{k}'] = fde_sums[k] / n
        return metrics

    @torch.no_grad()
    def plot_trajectories(self, loader, num_scenes=5, num_samples=5):
        """Create full scene plots: map features, agent boxes, GT + predicted trajectories."""
        import matplotlib.pyplot as plt

        eval_model = self._get_eval_model()
        eval_model.eval()
        num_hist = eval_model.num_historical_steps

        batch = next(iter(loader))
        batch = self._move_batch_to_device(batch)

        # Run rollouts (first greedy, rest top-k sampled)
        all_preds = []
        for si in range(num_samples):
            with self.accelerator.autocast():
                result = eval_model.inference(
                    batch, greedy=(si == 0))
            all_preds.append(result['pred_traj'].cpu())

        gt = result['gt'].cpu()
        valid = result['valid_mask'].cpu()

        # Batch vectors
        agent_nn = batch['agent']['num_nodes']
        if isinstance(agent_nn, int):
            agent_b = torch.zeros(agent_nn, dtype=torch.long)
        else:
            agent_nn_cpu = agent_nn.cpu()
            agent_b = torch.arange(len(agent_nn_cpu)).repeat_interleave(agent_nn_cpu)
        pt_b = batch['pt_token']['batch'].cpu()

        # Agent data
        a_pos = batch['agent']['position'].cpu()
        a_head = batch['agent']['heading'].cpu()
        a_shape = batch['agent']['shape'].cpu()
        a_type = batch['agent']['type'].cpu()
        a_valid = batch['agent']['valid_mask'].cpu()

        # Map data
        has_map = 'polygon_idx' in batch['pt_token']
        if has_map:
            pt_pos = batch['pt_token']['position'].cpu()
            pt_type = batch['pt_token']['type'].cpu()
            pt_poly = batch['pt_token']['polygon_idx'].cpu()

        n_sc = min(num_scenes, agent_b.max().item() + 1)
        ncols = min(n_sc, 5)
        nrows = math.ceil(n_sc / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 6 * nrows))
        if n_sc == 1:
            axes = [axes]
        else:
            axes = axes.flatten().tolist()

        for sc in range(n_sc):
            ax = axes[sc]

            if has_map:
                pm = pt_b == sc
                sc_pos_map = pt_pos[pm]
                sc_ptype = pt_type[pm]
                sc_poly = pt_poly[pm]

                for poly_id in sc_poly.unique():
                    sel = sc_poly == poly_id
                    pts = sc_pos_map[sel, :2].numpy()
                    rtype = sc_ptype[sel][0].item()
                    color = ROAD_COLORS.get(rtype, (0.5, 0.5, 0.5))
                    lw = ROAD_LW.get(rtype, 1)
                    ls = ROAD_LS.get(rtype, '-')
                    ax.plot(pts[:, 0], pts[:, 1], color=color,
                            linewidth=lw, linestyle=ls, zorder=1)

            am = agent_b == sc
            sc_pos = a_pos[am]
            sc_head = a_head[am]
            sc_shape = a_shape[am]
            sc_atype = a_type[am]
            sc_avalid = a_valid[am]
            sc_gt = gt[am]
            sc_valid = valid[am]
            sc_preds = [p[am] for p in all_preds]
            n_agents = sc_pos.shape[0]

            t_last = num_hist - 1

            for i in range(n_agents):
                atype = sc_atype[i].item()
                color = AGENT_COLORS.get(atype, np.array([0.5, 0.5, 0.5]))

                if sc_avalid[i, t_last]:
                    x = sc_pos[i, t_last, 0].item()
                    y = sc_pos[i, t_last, 1].item()
                    h = sc_head[i, t_last].item()
                    w = sc_shape[i, 0, 0].item()
                    length = sc_shape[i, 0, 1].item()
                    if length > 0 and w > 0:
                        _draw_box(ax, x, y, length, w, h, color, alpha=0.7)

                hv = sc_avalid[i, :num_hist]
                if hv.sum() > 1:
                    hp = sc_pos[i, :num_hist][hv].numpy()
                    ax.plot(hp[:, 0], hp[:, 1], color=color, linewidth=0.8,
                            linestyle=':', alpha=0.5, zorder=2)

                fv = sc_valid[i]
                if fv.sum() > 1:
                    gp = sc_gt[i][fv].numpy()
                    ax.plot(gp[:, 0], gp[:, 1], color='blue', linewidth=1.5,
                            linestyle='-', alpha=0.6, zorder=3,
                            label='GT' if i == 0 else None)

                if atype == 0 and sc_avalid[i, t_last] and fv.sum() > 0:
                    for si in range(num_samples):
                        pp = sc_preds[si][i].numpy()
                        lbl = None
                        if i == 0:
                            lbl = 'greedy' if si == 0 else (
                                'sample' if si == 1 else None)
                        ax.plot(pp[:, 0], pp[:, 1],
                                color=PRED_COLORS[si % len(PRED_COLORS)],
                                linewidth=1.0, alpha=0.7, zorder=3,
                                label=lbl)

            valid_at_t = sc_avalid[:, t_last]
            if valid_at_t.any():
                vp = sc_pos[valid_at_t, t_last, :2]
                cx = vp[:, 0].mean().item()
                cy = vp[:, 1].mean().item()
                spread = max(
                    (vp[:, 0].max() - vp[:, 0].min()).item(),
                    (vp[:, 1].max() - vp[:, 1].min()).item())
                pad = max(spread / 2 + 40, 60)
                ax.set_xlim(cx - pad, cx + pad)
                ax.set_ylim(cy - pad, cy + pad)

            ax.set_aspect('equal')
            ax.set_xticklabels([])
            ax.set_yticklabels([])
            ax.legend(fontsize=6, loc='upper right')
            ax.set_title(f'Scene {sc + 1}', fontsize=9)

        for idx in range(n_sc, len(axes)):
            axes[idx].set_visible(False)
        fig.suptitle(f'Epoch {self.epoch}', fontsize=11)
        fig.tight_layout()
        return fig

    def _run_id(self) -> str | None:
        if self.wandb_run is None:
            return None
        return getattr(self.wandb_run, 'id', None) or getattr(self.wandb_run, 'name', None)

    def _export_inference_model(self) -> torch.nn.Module:
        """Return merged plain-weight model for checkpoint export (mandatory merge_and_unload)."""
        if has_unmerged_peft_adapters(self.raw_model):
            return merge_and_unload_smart_model(self.raw_model, inplace=False)
        assert_no_unmerged_peft_adapters(self.raw_model, context='PufferPrediction._export_inference_model')
        return self.raw_model

    def save_state(self, state_dir: str | os.PathLike[str]) -> str:
        """Save full Accelerate state (model safetensors, optimizer, scheduler, RNG states)."""
        out_dir = Path(state_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.accelerator.wait_for_everyone()
        self.accelerator.save_state(str(out_dir), safe_serialization=True)

        if self.accelerator.is_main_process:
            run_id = self._run_id()
            meta: dict[str, Any] = {
                'epoch': int(self.epoch),
                'global_step': int(self.global_step),
                'config': self.config,
            }
            if run_id is not None:
                meta['wandb_run_id'] = str(run_id)
                meta['trackio_run_id'] = str(run_id)
            meta_path = out_dir / 'trainer_meta.json'
            tmp_meta = out_dir / f'.trainer_meta.json.tmp.{os.getpid()}'
            tmp_meta.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding='utf-8')
            os.replace(tmp_meta, meta_path)

        self.accelerator.wait_for_everyone()
        return str(out_dir)

    def load_state(self, state_dir: str | os.PathLike[str]) -> dict[str, Any]:
        """Restore full Accelerate state (model, optimizer, scheduler, and full RNG states)."""
        in_dir = Path(state_dir)
        self.accelerator.load_state(str(in_dir))
        meta_path = in_dir / 'trainer_meta.json'
        meta: dict[str, Any] = {}
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
            self.epoch = int(meta.get('epoch', self.epoch))
            self.global_step = int(meta.get('global_step', self.global_step))
        return meta

    def save_checkpoint(self, path=None, *, save_accel_state: bool = True):
        """Save merged inference ``.safetensors`` (with ``shared_aliases`` & ``format='pt'``) + Accelerate RNG state.

        When PEFT LoRA is active, exports merged weights into ``.safetensors`` (via mandatory
        ``merge_and_unload()`` on a copy) and also writes the raw PEFT adapter directory to
        ``<stem>.adapter/``.
        """
        from pufferlib.checkpoints import companion_state_path, is_safetensors_path, save_safetensors_shared

        if path is None:
            os.makedirs(self.checkpoint_dir, exist_ok=True)
            path = os.path.join(
                self.checkpoint_dir, f'epoch_{self.epoch:03d}.safetensors')

        run_id = self._run_id()

        if is_safetensors_path(path):
            accel_state_dir = Path(path).with_suffix('.accel_state')
            if self.accelerator.is_main_process:
                export_model = self._export_inference_model()
                assert_no_unmerged_peft_adapters(export_model, context='PufferPrediction.save_checkpoint')

                meta = {
                    'epoch': int(self.epoch),
                    'global_step': int(self.global_step),
                    'config': self.config,
                }
                if run_id is not None:
                    meta['wandb_run_id'] = str(run_id)
                    meta['trackio_run_id'] = str(run_id)

                save_safetensors_shared(
                    export_model.state_dict(),
                    path,
                    metadata=meta,
                )

                # If PEFT LoRA is active, also persist the compact adapter-only directory
                if has_unmerged_peft_adapters(self.raw_model) and hasattr(self.raw_model, 'save_pretrained'):
                    adapter_dir = Path(path).with_suffix('.adapter')
                    adapter_dir.mkdir(parents=True, exist_ok=True)
                    self.raw_model.save_pretrained(str(adapter_dir), safe_serialization=True)

                state_path = companion_state_path(path)
                state = {
                    'epoch': self.epoch,
                    'global_step': self.global_step,
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict(),
                    'scaler_state_dict': self.scaler.state_dict() if self.scaler is not None else {},
                    'config': self.config,
                }
                if save_accel_state:
                    state['accel_state_dir'] = str(accel_state_dir)
                if run_id is not None:
                    state['wandb_run_id'] = run_id
                    state['trackio_run_id'] = run_id
                tmp_state = f'{state_path}.tmp.{os.getpid()}'
                torch.save(state, tmp_state)
                os.replace(tmp_state, state_path)

            if save_accel_state:
                self.save_state(accel_state_dir)
            else:
                self.accelerator.wait_for_everyone()
            return path

        if self.accelerator.is_main_process:
            export_model = self._export_inference_model()
            assert_no_unmerged_peft_adapters(export_model, context='PufferPrediction.save_checkpoint(.pt)')
            ckpt = {
                'epoch': self.epoch,
                'global_step': self.global_step,
                'model_state_dict': export_model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': self.scheduler.state_dict(),
                'scaler_state_dict': self.scaler.state_dict() if self.scaler is not None else {},
                'config': self.config,
            }
            if run_id is not None:
                ckpt['wandb_run_id'] = run_id
            torch.save(ckpt, path)
        self.accelerator.wait_for_everyone()
        return path

    def load_checkpoint(self, path):
        """Load training state from Accelerate state dir, ``.safetensors`` (+ RNG state/sidecar), or legacy ``.pt``."""
        from pufferlib.checkpoints import (
            companion_state_path,
            is_safetensors_path,
            load_smart_checkpoint,
            peek_checkpoint_metadata,
        )

        path_obj = Path(path)
        if path_obj.is_dir():
            return self.load_state(path_obj)

        if is_safetensors_path(path):
            accel_state_dir = path_obj.with_suffix('.accel_state')
            state_path = companion_state_path(path)
            if accel_state_dir.is_dir():
                meta = self.load_state(accel_state_dir)
                ckpt: dict[str, Any] = dict(peek_checkpoint_metadata(path))
                if state_path.exists():
                    sidecar = torch.load(state_path, map_location='cpu', weights_only=False)
                    if isinstance(sidecar, dict):
                        ckpt.update(sidecar)
                ckpt.update(meta)
                self.epoch = int(ckpt.get('epoch', self.epoch))
                self.global_step = int(ckpt.get('global_step', self.global_step))
                return ckpt

            # Wave 1 fallback when only .safetensors + .state.pt sidecar exist
            state_dict, meta = load_smart_checkpoint(path, device=self.device)
            self.raw_model.load_state_dict(state_dict)
            ckpt = {'model_state_dict': state_dict, **meta}
            if state_path.exists():
                sidecar = torch.load(state_path, map_location=self.device, weights_only=False)
                if isinstance(sidecar, dict):
                    ckpt.update(sidecar)
        else:
            ckpt = torch.load(path, map_location=self.device, weights_only=False)
            self.raw_model.load_state_dict(ckpt['model_state_dict'])

        if 'optimizer_state_dict' in ckpt:
            self.optimizer.load_state_dict(ckpt['optimizer_state_dict'])

        if 'scheduler_state_dict' in ckpt:
            self.scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        else:
            for _ in range(ckpt.get('epoch', 0)):
                self.scheduler.step()

        if 'scaler_state_dict' in ckpt and self.scaler is not None and ckpt['scaler_state_dict']:
            self.scaler.load_state_dict(ckpt['scaler_state_dict'])

        self.epoch = ckpt.get('epoch', 0)
        self.global_step = ckpt.get('global_step', 0)
        return ckpt

    def finish(self) -> None:
        """Synchronize all ranks before tearing down the Accelerate process group."""
        end_accelerator_training(self.accelerator)

    def print_dashboard(self, train_metrics, val_metrics,
                        train_traj=None, val_traj=None):
        """Print training progress."""
        lr = self.scheduler.get_last_lr()[0]
        line = (f"Epoch {self.epoch:3d} | "
                f"LR: {lr:.2e} | "
                f"TrLoss: {train_metrics['train_loss']:.4f} | "
                f"TrAcc: {train_metrics['train_accuracy']:.4f} | "
                f"VlLoss: {val_metrics['val_loss']:.4f} | "
                f"VlAcc: {val_metrics['val_accuracy']:.4f}")
        if train_traj:
            line += (f" | TrADE1: {train_traj['minADE_1']:.2f}"
                     f" | TrFDE1: {train_traj['minFDE_1']:.2f}"
                     f" | TrADE5: {train_traj['minADE_5']:.2f}"
                     f" | TrFDE5: {train_traj['minFDE_5']:.2f}")
        if val_traj:
            line += (f" | VlADE1: {val_traj['minADE_1']:.2f}"
                     f" | VlFDE1: {val_traj['minFDE_1']:.2f}"
                     f" | VlADE5: {val_traj['minADE_5']:.2f}"
                     f" | VlFDE5: {val_traj['minFDE_5']:.2f}")
        print(line)


def _fig_to_trackio_image(fig):
    """Convert a matplotlib Figure to a trackio.Image without requiring wandb."""
    import trackio

    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    return trackio.Image(rgb)


def _setup_wandb_metrics(wandb_run):
    """No-op compatibility hook (Trackio handles metric step axes automatically)."""
    _ = wandb_run


def load_config(config_path: str) -> dict:
    """Load configuration from .ini file (resolving package config/ fallback if needed)."""
    resolved_path = config_path
    if not os.path.exists(resolved_path):
        pkg_candidate = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), config_path)
        if os.path.exists(pkg_candidate):
            resolved_path = pkg_candidate
    parser = configparser.ConfigParser()
    parser.read(resolved_path)
    config = {}
    for section in parser.sections():
        config[section] = dict(parser[section])
    return config


def warmup_cache(args):
    """Pre-build dataset cache using multiprocessing for fast training startup."""
    from multiprocessing import Pool

    config = load_config(args.config)
    data_cfg = config.get('data', config)
    cache_dir = data_cfg.get('cache_dir', None)
    if not cache_dir or cache_dir in ('None', ''):
        print("ERROR: cache_dir not set in config. Set [data] cache_dir = /path/to/cache")
        return

    data_dir = data_cfg.get('data_dir', '')
    num_workers = args.workers
    splits = [data_cfg.get('train_split', 'training'),
              data_cfg.get('val_split', 'validation')]

    from pufferlib.prediction.binary_reader import list_binary_files
    from pufferlib.prediction.dataset import WaymoBinaryDataset

    ds_kwargs = dict(
        data_dir=data_dir,
        num_historical_steps=int(data_cfg.get('num_historical_steps', 11)),
        num_future_steps=int(data_cfg.get('num_future_steps', 80)),
        max_agents=int(data_cfg.get('max_agents', -1)),
        shift=int(data_cfg.get('shift', 5)),
        cache_dir=cache_dir,
        num_actions=int(config.get('model', {}).get('num_actions', -1)),
    )

    def _process_one(item):
        idx, split = item
        try:
            ds = WaymoBinaryDataset(split=split, max_files=-1, **ds_kwargs)
            ds[idx]
            return 'ok'
        except Exception as e:
            return f'err:{e}'

    for split in splits:
        files = list_binary_files(data_dir, split)
        cache_split_dir = os.path.join(cache_dir, split)

        cached = 0
        todo = []
        for i, f in enumerate(files):
            cp = os.path.join(cache_split_dir, Path(f).stem + '.pt')
            if os.path.exists(cp):
                cached += 1
            else:
                todo.append((i, split))

        print(f"[{split}] {len(files)} total, {cached} cached, {len(todo)} to process")
        if not todo:
            continue

        t0 = time.time()
        pool = Pool(num_workers)
        try:
            results = []
            for i, r in enumerate(pool.imap_unordered(_process_one, todo, chunksize=64)):
                results.append(r)
                if (i + 1) % 5000 == 0:
                    elapsed = time.time() - t0
                    rate = (i + 1) / elapsed
                    eta = (len(todo) - i - 1) / rate / 60
                    errs = sum(1 for x in results if str(x).startswith('err'))
                    print(f"  {i+1}/{len(todo)} ({rate:.0f}/s, ETA {eta:.0f}min, {errs} errors)")
            pool.close()
            pool.join()
        except BaseException:
            pool.terminate()
            pool.join()
            raise

        elapsed = time.time() - t0
        errs = sum(1 for x in results if str(x).startswith('err'))
        print(f"  Done: {len(results)} in {elapsed/60:.1f}min ({errs} errors)")


def pretrain(args):
    """Phase 1: Supervised pretraining on Waymo .bin files (Accelerate-unified)."""
    config = load_config(args.config)
    model_cfg = config.get('model', {})
    train_cfg = config.setdefault('train', {})

    if getattr(args, 'mixed_precision', None) is not None:
        train_cfg['mixed_precision'] = args.mixed_precision
    if getattr(args, 'gradient_accumulation_steps', None) is not None:
        train_cfg['gradient_accumulation_steps'] = str(args.gradient_accumulation_steps)
    if getattr(args, 'ce_backend', None) is not None:
        model_cfg['ce_backend'] = args.ce_backend

    accelerator = build_prediction_accelerator(
        config,
        device=train_cfg.get('device', 'cuda'),
    )
    wandb_run = None
    prev_trackio_state = None
    try:
        max_epochs = int(train_cfg.get('max_epochs', 100))
        traj_eval_interval = int(train_cfg.get('traj_eval_interval', 5))

        # Header-only checkpoint metadata peek for Trackio resume
        resume_ckpt_meta = None
        if args.resume is not None:
            from pufferlib.checkpoints import peek_checkpoint_metadata

            resume_path = Path(args.resume)
            if resume_path.is_dir() and (resume_path / 'trainer_meta.json').is_file():
                resume_ckpt_meta = json.loads((resume_path / 'trainer_meta.json').read_text(encoding='utf-8'))
            elif resume_path.is_file():
                resume_ckpt_meta = peek_checkpoint_metadata(resume_path)

        resume_run_id = getattr(args, 'trackio_run_id', None) or args.wandb_run_id
        if resume_run_id is None and resume_ckpt_meta is not None:
            resume_run_id = (
                resume_ckpt_meta.get('trackio_run_id')
                or resume_ckpt_meta.get('wandb_run_id')
            )

        ckpt_dir = train_cfg.get('checkpoint_dir', 'experiments/prediction')
        wandb_run, prev_trackio_state = _init_rank0_trackio(
            accelerator=accelerator,
            project='puffer-prediction',
            name=resume_run_id or f'pretrain_{time.strftime("%Y%m%d_%H%M%S")}',
            config={
                **model_cfg,
                **train_cfg,
                'world_size': accelerator.num_processes,
                'mixed_precision': str(accelerator.mixed_precision),
                'gradient_accumulation_steps': accelerator.gradient_accumulation_steps,
            },
            trackio_dir=getattr(args, 'trackio_dir', None),
            fallback_dir=os.path.join(ckpt_dir, 'trackio'),
        )

        if accelerator.is_main_process:
            print(
                f"Creating dataloaders (pretrain mode, world_size={accelerator.num_processes}, "
                f"mixed_precision={accelerator.mixed_precision}, "
                f"grad_accum={accelerator.gradient_accumulation_steps})..."
            )

        # Let Accelerator handle distributed sharding cleanly (distributed=False avoids double DistributedSampler)
        train_loader, val_loader = create_dataloaders(
            config, mode='pretrain', distributed=False)

        # Fixed eval subset (2000 scenarios, deterministic) for trajectory metrics
        eval_size = int(train_cfg.get('eval_size', 2000))
        eval_size = min(eval_size, len(val_loader.dataset))
        eval_gen = torch.Generator().manual_seed(42)
        eval_indices = torch.randperm(
            len(val_loader.dataset), generator=eval_gen)[:eval_size].tolist()
        eval_subset = torch.utils.data.Subset(val_loader.dataset, eval_indices)
        eval_loader = DataLoader(
            eval_subset,
            batch_size=int(config.get('data', {}).get('batch_size', 4)),
            shuffle=False,
            num_workers=int(config.get('data', {}).get('num_workers', 8)),
            pin_memory=torch.cuda.is_available(),
            collate_fn=val_loader.collate_fn,
        )

        if accelerator.is_main_process:
            print(f"Train: {len(train_loader.dataset)} scenarios, "
                  f"Val: {len(val_loader.dataset)} scenarios, "
                  f"Eval subset: {len(eval_subset)} scenarios")

        model = _create_model(model_cfg)
        if accelerator.is_main_process:
            num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"Model parameters: {num_params:,}")

        trainer = PufferPrediction(
            config,
            model,
            train_loader,
            val_loader,
            device=accelerator.device,
            wandb_run=wandb_run,
            local_rank=accelerator.local_process_index,
            accelerator=accelerator,
        )

        # Resume from checkpoint if specified
        start_epoch = 0
        if args.resume is not None:
            if accelerator.is_main_process:
                print(f"Resuming from checkpoint: {args.resume}")
            trainer.load_checkpoint(args.resume)
            start_epoch = trainer.epoch
            if accelerator.is_main_process:
                print(f"  Resumed at epoch {start_epoch}, "
                      f"global_step {trainer.global_step}")

        for epoch in range(start_epoch, max_epochs):
            t0 = time.time()
            train_metrics = trainer.train_epoch()
            trainer.scheduler.step()
            val_metrics = trainer.validate()

            # Compute trajectory metrics on fixed eval subset (rank 0 only)
            train_traj = None
            val_traj = None
            traj_fig = None
            train_traj_fig = None
            is_fast_inference = model_cfg.get('model_type', 'smart') == 'simpl'
            train_max_batches = None if is_fast_inference else 3
            val_max_batches = None if is_fast_inference else 50
            if accelerator.is_main_process and (epoch + 1) % traj_eval_interval == 0:
                train_traj = trainer.compute_trajectory_metrics(
                    train_loader, max_batches=train_max_batches, ks=(1, 5))
                val_traj = trainer.compute_trajectory_metrics(
                    eval_loader, max_batches=val_max_batches, ks=(1, 5))
                traj_fig = trainer.plot_trajectories(eval_loader, num_scenes=10)
                train_traj_fig = trainer.plot_trajectories(
                    train_loader, num_scenes=10)

            elapsed = time.time() - t0

            if accelerator.is_main_process:
                trainer.print_dashboard(train_metrics, val_metrics,
                                        train_traj, val_traj)
                print(f"  ({elapsed:.1f}s)")

                if wandb_run:
                    import matplotlib.pyplot as plt

                    log_dict = {
                        'epoch': epoch + 1,
                        'train/lr': trainer.scheduler.get_last_lr()[0],
                        **{f'train/{k}': v for k, v in train_metrics.items()},
                        **{f'val/{k}': v for k, v in val_metrics.items()},
                        'epoch_time_s': elapsed,
                    }
                    if train_traj:
                        log_dict.update({
                            f'train/{k}': v for k, v in train_traj.items()})
                    if val_traj:
                        log_dict.update({
                            f'val/{k}': v for k, v in val_traj.items()})
                    if traj_fig is not None:
                        log_dict['val/trajectories'] = _fig_to_trackio_image(traj_fig)
                        plt.close(traj_fig)
                    if train_traj_fig is not None:
                        log_dict['train/trajectories'] = _fig_to_trackio_image(train_traj_fig)
                        plt.close(train_traj_fig)
                    wandb_run.log(log_dict)

            # Collective checkpoint save (all ranks participate in Accelerator save_state)
            if (epoch + 1) % int(train_cfg.get('checkpoint_interval', 5)) == 0:
                path = trainer.save_checkpoint()
                if accelerator.is_main_process:
                    print(f"  Saved checkpoint: {path}")

            accelerator.wait_for_everyone()
    finally:
        _finish_rank0_trackio(accelerator, wandb_run, prev_trackio_state)
        end_accelerator_training(accelerator)


def finetune(args):
    """Phase 2: Fine-tuning on policy-collected transitions (Accelerate + opt-in [peft])."""
    config = load_config(args.config)
    model_cfg = config.get('model', {})
    train_cfg = config.setdefault('train', {})
    finetune_cfg = config.get('finetune', {})

    if getattr(args, 'mixed_precision', None) is not None:
        train_cfg['mixed_precision'] = args.mixed_precision
    if getattr(args, 'gradient_accumulation_steps', None) is not None:
        train_cfg['gradient_accumulation_steps'] = str(args.gradient_accumulation_steps)
    if getattr(args, 'ce_backend', None) is not None:
        model_cfg['ce_backend'] = args.ce_backend

    # Validate PEFT options up-front (unconditionally rejects use_dora=True before DDP/data init)
    peft_settings = _resolve_finetune_peft_settings(finetune_cfg, args=args)

    accelerator = build_prediction_accelerator(
        config,
        device=train_cfg.get('device', 'cuda'),
    )
    wandb_run = None
    prev_trackio_state = None
    try:
        max_epochs = int(finetune_cfg.get('max_epochs', 50))
        pretrain_ckpt = finetune_cfg.get('pretrain_ckpt', '')
        traj_eval_interval = int(train_cfg.get('traj_eval_interval', 5))

        # Header-only checkpoint metadata peek for Trackio resume
        resume_ckpt_meta = None
        if args.resume is not None:
            from pufferlib.checkpoints import peek_checkpoint_metadata

            resume_path = Path(args.resume)
            if resume_path.is_dir() and (resume_path / 'trainer_meta.json').is_file():
                resume_ckpt_meta = json.loads((resume_path / 'trainer_meta.json').read_text(encoding='utf-8'))
            elif resume_path.is_file():
                resume_ckpt_meta = peek_checkpoint_metadata(resume_path)

        resume_run_id = getattr(args, 'trackio_run_id', None) or args.wandb_run_id
        if resume_run_id is None and resume_ckpt_meta is not None:
            resume_run_id = (
                resume_ckpt_meta.get('trackio_run_id')
                or resume_ckpt_meta.get('wandb_run_id')
            )

        ckpt_dir = train_cfg.get('checkpoint_dir', 'experiments/prediction')
        wandb_run, prev_trackio_state = _init_rank0_trackio(
            accelerator=accelerator,
            project='puffer-prediction',
            name=resume_run_id or f'finetune_{time.strftime("%Y%m%d_%H%M%S")}',
            config={
                **model_cfg,
                **finetune_cfg,
                'world_size': accelerator.num_processes,
                'mixed_precision': str(accelerator.mixed_precision),
                'gradient_accumulation_steps': accelerator.gradient_accumulation_steps,
                'peft_enabled': peft_settings['enabled'],
                'peft_method': peft_settings['peft_method'],
                'lora_r': peft_settings['r'],
                'lora_alpha': peft_settings['lora_alpha'],
                'use_rslora': peft_settings['use_rslora'],
            },
            trackio_dir=getattr(args, 'trackio_dir', None),
            fallback_dir=os.path.join(ckpt_dir, 'trackio'),
        )

        if accelerator.is_main_process:
            print(
                f"Creating dataloaders (finetune mode, world_size={accelerator.num_processes}, "
                f"peft={peft_settings['peft_method']})..."
            )

        train_loader, val_loader = create_dataloaders(
            config, mode='finetune', distributed=False)

        if accelerator.is_main_process:
            print(f"Train: {len(train_loader.dataset)} scenarios, "
                  f"Val: {len(val_loader.dataset)} scenarios")

        model = _create_model(model_cfg)

        # Skip pretrain_ckpt when resuming (resume includes model weights)
        if args.resume is None and pretrain_ckpt and os.path.exists(pretrain_ckpt):
            from pufferlib.checkpoints import load_smart_checkpoint

            if accelerator.is_main_process:
                print(f"Loading pretrained checkpoint: {pretrain_ckpt}")
            sd, _ = load_smart_checkpoint(pretrain_ckpt, device='cpu')
            model.load_state_dict(sd)

        # Opt-in [peft] LoRA / rsLoRA wrapping BEFORE Accelerator.prepare()
        if peft_settings['enabled']:
            model = apply_smart_lora(
                model,
                r=peft_settings['r'],
                lora_alpha=peft_settings['lora_alpha'],
                lora_dropout=peft_settings['lora_dropout'],
                use_rslora=peft_settings['use_rslora'],
                use_dora=False,
                peft_method=peft_settings['peft_method'],
            )
            if accelerator.is_main_process:
                total_p = sum(p.numel() for p in model.parameters())
                train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
                print(
                    f"PEFT {peft_settings['peft_method']} enabled: "
                    f"{train_p:,} / {total_p:,} trainable params ({100.0 * train_p / max(total_p, 1):.2f}%)"
                )

        # Override learning rate for fine-tuning
        train_cfg['learning_rate'] = finetune_cfg.get('learning_rate', '1e-4')

        trainer = PufferPrediction(
            config,
            model,
            train_loader,
            val_loader,
            device=accelerator.device,
            wandb_run=wandb_run,
            local_rank=accelerator.local_process_index,
            accelerator=accelerator,
        )

        # Resume from checkpoint if specified
        start_epoch = 0
        if args.resume is not None:
            if accelerator.is_main_process:
                print(f"Resuming from checkpoint: {args.resume}")
            trainer.load_checkpoint(args.resume)
            start_epoch = trainer.epoch
            if accelerator.is_main_process:
                print(f"  Resumed at epoch {start_epoch}, "
                      f"global_step {trainer.global_step}")

        for epoch in range(start_epoch, max_epochs):
            t0 = time.time()
            train_metrics = trainer.train_epoch()
            trainer.scheduler.step()
            val_metrics = trainer.validate()

            train_traj = None
            val_traj = None
            traj_fig = None
            train_traj_fig = None
            if accelerator.is_main_process and (epoch + 1) % traj_eval_interval == 0:
                train_traj = trainer.compute_trajectory_metrics(
                    train_loader, max_batches=3, ks=(1, 5))
                val_traj = trainer.compute_trajectory_metrics(
                    val_loader, max_batches=3, ks=(1, 5))
                traj_fig = trainer.plot_trajectories(val_loader, num_scenes=5)
                train_traj_fig = trainer.plot_trajectories(
                    train_loader, num_scenes=5)

            elapsed = time.time() - t0

            if accelerator.is_main_process:
                trainer.print_dashboard(train_metrics, val_metrics,
                                        train_traj, val_traj)
                print(f"  ({elapsed:.1f}s)")

                if wandb_run:
                    import matplotlib.pyplot as plt

                    log_dict = {
                        'epoch': epoch + 1,
                        'train/lr': trainer.scheduler.get_last_lr()[0],
                        **{f'train/{k}': v for k, v in train_metrics.items()},
                        **{f'val/{k}': v for k, v in val_metrics.items()},
                        'epoch_time_s': elapsed,
                    }
                    if train_traj:
                        log_dict.update({
                            f'train/{k}': v for k, v in train_traj.items()})
                    if val_traj:
                        log_dict.update({
                            f'val/{k}': v for k, v in val_traj.items()})
                    if traj_fig is not None:
                        log_dict['val/trajectories'] = _fig_to_trackio_image(traj_fig)
                        plt.close(traj_fig)
                    if train_traj_fig is not None:
                        log_dict['train/trajectories'] = _fig_to_trackio_image(train_traj_fig)
                        plt.close(train_traj_fig)
                    wandb_run.log(log_dict)

            if (epoch + 1) % int(finetune_cfg.get('checkpoint_interval', 5)) == 0:
                path = trainer.save_checkpoint()
                if accelerator.is_main_process:
                    print(f"  Saved checkpoint: {path}")

            accelerator.wait_for_everyone()
    finally:
        _finish_rank0_trackio(accelerator, wandb_run, prev_trackio_state)
        end_accelerator_training(accelerator)


def main():
    parser = argparse.ArgumentParser(description='SMART Prediction Model Training')
    subparsers = parser.add_subparsers(dest='command')

    pretrain_parser = subparsers.add_parser('pretrain', help='Supervised pretraining')
    pretrain_parser.add_argument('--config', type=str,
                                 default='config/prediction/smart.ini')
    pretrain_parser.add_argument('--resume', type=str, default=None,
                                 help='Path to checkpoint or Accelerate state directory to resume from')
    pretrain_parser.add_argument('--mixed-precision', type=str, default=None,
                                 choices=('no', 'bf16', 'fp16'),
                                 help='Accelerate mixed precision override')
    pretrain_parser.add_argument('--gradient-accumulation-steps', type=int, default=None,
                                 help='Accelerate gradient accumulation steps override')
    pretrain_parser.add_argument('--ce-backend', type=str, default=None,
                                 choices=('torch', 'flash-attn-ops', 'liger'),
                                 help='SMART training CE backend override')
    pretrain_parser.add_argument('--trackio-dir', type=str, default=None,
                                 help='Local directory for Trackio SQLite/media storage')
    pretrain_parser.add_argument('--trackio-run-id', type=str, default=None,
                                 help='Trackio run name/ID to resume (overrides checkpoint value)')
    pretrain_parser.add_argument('--wandb-run-id', type=str, default=None,
                                 help='Deprecated alias for --trackio-run-id')

    finetune_parser = subparsers.add_parser('finetune', help='RL fine-tuning')
    finetune_parser.add_argument('--config', type=str,
                                 default='config/prediction/smart.ini')
    finetune_parser.add_argument('--resume', type=str, default=None,
                                 help='Path to checkpoint or Accelerate state directory to resume from')
    finetune_parser.add_argument('--mixed-precision', type=str, default=None,
                                 choices=('no', 'bf16', 'fp16'),
                                 help='Accelerate mixed precision override')
    finetune_parser.add_argument('--gradient-accumulation-steps', type=int, default=None,
                                 help='Accelerate gradient accumulation steps override')
    finetune_parser.add_argument('--ce-backend', type=str, default=None,
                                 choices=('torch', 'flash-attn-ops', 'liger'),
                                 help='SMART training CE backend override')
    finetune_parser.add_argument('--peft', type=str, default=None,
                                 choices=('none', 'lora', 'rslora'),
                                 help='Opt-in PEFT adapter mode (requires [peft] extra)')
    finetune_parser.add_argument('--lora-r', type=int, default=None,
                                 help='LoRA rank (default: config value or 8)')
    finetune_parser.add_argument('--lora-alpha', type=int, default=None,
                                 help='LoRA alpha (default: config value or 16)')
    finetune_parser.add_argument('--lora-dropout', type=float, default=None,
                                 help='LoRA dropout (default: config value or 0.0)')
    finetune_parser.add_argument('--use-rslora', action='store_true',
                                 help='Enable rank-stabilized LoRA (rsLoRA)')
    finetune_parser.add_argument('--use-dora', action='store_true',
                                 help='Forbidden (always raises ValueError)')
    finetune_parser.add_argument('--trackio-dir', type=str, default=None,
                                 help='Local directory for Trackio SQLite/media storage')
    finetune_parser.add_argument('--trackio-run-id', type=str, default=None,
                                 help='Trackio run name/ID to resume (overrides checkpoint value)')
    finetune_parser.add_argument('--wandb-run-id', type=str, default=None,
                                 help='Deprecated alias for --trackio-run-id')

    cache_parser = subparsers.add_parser('warmup-cache',
                                         help='Pre-build dataset cache with multiprocessing')
    cache_parser.add_argument('--config', type=str,
                              default='config/prediction/smart.ini')
    cache_parser.add_argument('--workers', type=int, default=80,
                              help='Number of parallel workers (default: 80)')

    args = parser.parse_args()

    if args.command == 'pretrain':
        pretrain(args)
    elif args.command == 'finetune':
        finetune(args)
    elif args.command == 'warmup-cache':
        warmup_cache(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
