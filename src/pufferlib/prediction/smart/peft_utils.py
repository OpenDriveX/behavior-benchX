# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Opt-in PEFT (LoRA / rsLoRA) utilities and anti-drift guards for SMART.

Design rules (verified in Wave 4 Decision Report):
- Strictly opt-in: ``peft`` is NEVER imported at module import time so default installs
  without the ``[peft]`` optional extra import and run with zero errors.
- Targets only SMART ``AttentionLayer``'s 10 pure ``nn.Linear`` projections plus
  ``modules_to_save=["head"]`` (and ``token_predict_head`` on full ``PredictionModel``).
- Rejects DoRA (``use_dora=True`` or ``peft_method="dora"``) with ``ValueError`` before
  even attempting to import ``peft``.
- Enforces mandatory ``merge_and_unload()`` + hard assertion guards before both export
  and eval entrypoints so ``AttentionLayer.pack_eval_weights()`` can never silently drop
  100% of ``ΔW``.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from torch import nn


SMART_LORA_TARGET_MODULES: tuple[str, ...] = (
    "to_q",
    "to_k",
    "to_v",
    "to_k_r",
    "to_v_r",
    "to_s",
    "to_g",
    "to_out",
    "ff_mlp.0",
    "ff_mlp.3",
)

SMART_LORA_DEFAULT_MODULES_TO_SAVE: tuple[str, ...] = ("head",)
_ALLOWED_PEFT_METHODS = frozenset({"", "none", "lora", "rslora"})


def is_peft_available() -> bool:
    """Return True when the optional ``peft`` package is importable."""
    return importlib.util.find_spec("peft") is not None


def _import_peft() -> Any:
    try:
        import peft
    except ImportError as exc:
        raise ImportError(
            "Optional dependency 'peft' is required for SMART LoRA/rsLoRA finetuning or adapter loading. "
            "Install the opt-in extra (e.g., `uv sync --extra peft` or `pip install 'behavior-benchX[peft]'`)."
        ) from exc
    return peft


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
    raise ValueError(f"Cannot parse boolean option value: {value!r}")


def validate_smart_peft_options(
    *,
    use_dora: bool = False,
    peft_method: str | None = None,
    r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.0,
) -> None:
    """Validate SMART PEFT options, unconditionally rejecting DoRA with ``ValueError``."""
    method_norm = "" if peft_method is None else str(peft_method).strip().lower()
    if _parse_bool(use_dora, default=False) or method_norm == "dora":
        raise ValueError(
            "DoRA (use_dora=True) is forbidden for SMART finetuning (1.63x-3.10x slower, "
            "+24% to +82% higher VRAM). Use standard LoRA or rsLoRA (use_rslora=True) instead."
        )
    if method_norm not in _ALLOWED_PEFT_METHODS:
        raise ValueError(
            f"Unsupported SMART peft_method={peft_method!r}; expected one of 'none', 'lora', 'rslora'."
        )
    if int(r) <= 0:
        raise ValueError(f"LoRA rank r must be > 0, got {r!r}")
    if int(lora_alpha) <= 0:
        raise ValueError(f"LoRA lora_alpha must be > 0, got {lora_alpha!r}")
    dropout_f = float(lora_dropout)
    if not (0.0 <= dropout_f < 1.0):
        raise ValueError(f"LoRA lora_dropout must be in [0.0, 1.0), got {lora_dropout!r}")


def resolve_smart_modules_to_save(
    model: nn.Module | None = None,
    modules_to_save: Sequence[str] | None = None,
) -> list[str]:
    """Resolve ``modules_to_save`` preserving ``["head"]`` and unfreezing ``token_predict_head`` on PredictionModel."""
    if modules_to_save is not None:
        return [str(m) for m in modules_to_save]
    if model is None:
        return list(SMART_LORA_DEFAULT_MODULES_TO_SAVE)
    leaf_names = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules() if name}
    resolved = ["head"]
    if "token_predict_head" in leaf_names and "token_predict_head" not in resolved:
        resolved.append("token_predict_head")
    return resolved


def resolve_non_linear_exclusions(
    model: nn.Module | None,
    targets: Sequence[str],
) -> list[str] | None:
    """Exclude non-``nn.Linear`` submodules whose name collides with a target (e.g. ``FourierEmbedding.to_out``)."""
    if model is None:
        return None
    excluded: list[str] = []
    for full_name, mod in model.named_modules():
        if not full_name or isinstance(mod, nn.Linear):
            continue
        if any(full_name == t or full_name.endswith(f".{t}") for t in targets):
            excluded.append(full_name)
    return excluded or None


def build_smart_lora_config(
    *,
    r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.0,
    use_rslora: bool = False,
    use_dora: bool = False,
    peft_method: str | None = None,
    target_modules: Sequence[str] | None = None,
    modules_to_save: Sequence[str] | None = None,
    bias: str = "none",
    model: nn.Module | None = None,
) -> Any:
    """Build a PEFT ``LoraConfig`` for SMART AttentionLayer LoRA / rsLoRA finetuning."""
    validate_smart_peft_options(
        use_dora=use_dora,
        peft_method=peft_method,
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
    )
    method_norm = "" if peft_method is None else str(peft_method).strip().lower()
    effective_rslora = _parse_bool(use_rslora, default=False) or method_norm == "rslora"

    peft = _import_peft()
    targets = list(SMART_LORA_TARGET_MODULES if target_modules is None else target_modules)
    save_mods = resolve_smart_modules_to_save(model=model, modules_to_save=modules_to_save)
    exclude_mods = resolve_non_linear_exclusions(model, targets)
    kwargs: dict[str, Any] = {
        "r": int(r),
        "lora_alpha": int(lora_alpha),
        "lora_dropout": float(lora_dropout),
        "use_rslora": effective_rslora,
        "use_dora": False,
        "target_modules": targets,
        "modules_to_save": save_mods,
        "bias": bias,
    }
    if exclude_mods:
        kwargs["exclude_modules"] = exclude_mods
    return peft.LoraConfig(**kwargs)


def apply_smart_lora(
    model: nn.Module,
    *,
    r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.0,
    use_rslora: bool = False,
    use_dora: bool = False,
    peft_method: str | None = None,
    target_modules: Sequence[str] | None = None,
    modules_to_save: Sequence[str] | None = None,
    bias: str = "none",
) -> nn.Module:
    """Wrap a SMART model with opt-in PEFT LoRA / rsLoRA adapters."""
    lora_config = build_smart_lora_config(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        use_rslora=use_rslora,
        use_dora=use_dora,
        peft_method=peft_method,
        target_modules=target_modules,
        modules_to_save=modules_to_save,
        bias=bias,
        model=model,
    )
    peft = _import_peft()
    return peft.get_peft_model(model, lora_config)


def is_peft_adapter_module(module: nn.Module) -> bool:
    """Return True if a single module is an unmerged/wrapped PEFT adapter or tuner wrapper."""
    if hasattr(module, "peft_config") or hasattr(module, "merge_and_unload"):
        return True
    if hasattr(module, "lora_A") and hasattr(module, "lora_B"):
        return True
    if hasattr(module, "base_layer") and hasattr(module, "active_adapters"):
        return True
    if hasattr(module, "modules_to_save") and hasattr(module, "original_module"):
        return True
    return False


def find_unmerged_peft_modules(module: nn.Module) -> list[str]:
    """Return qualified names of any PEFT/LoRA wrapper modules still present in ``module``."""
    offenders: list[str] = []
    if hasattr(module, "peft_config") or hasattr(module, "merge_and_unload"):
        offenders.append(f"<root:{type(module).__name__}>")
    if not hasattr(module, "named_modules"):
        return offenders
    for name, sub in module.named_modules():
        if not name:
            continue
        if (
            (hasattr(sub, "lora_A") and hasattr(sub, "lora_B"))
            or (hasattr(sub, "base_layer") and hasattr(sub, "active_adapters"))
            or (hasattr(sub, "modules_to_save") and hasattr(sub, "original_module"))
        ):
            offenders.append(name)
    return offenders


def has_unmerged_peft_adapters(module: nn.Module) -> bool:
    """Return True if ``module`` contains any unmerged/unloaded PEFT/LoRA adapters."""
    return bool(find_unmerged_peft_modules(module))


def assert_no_unmerged_peft_adapters(module: nn.Module, *, context: str = "") -> None:
    """Hard runtime guard rejecting unmerged PEFT/LoRA adapters before export or eval."""
    offenders = find_unmerged_peft_modules(module)
    if offenders:
        preview = ", ".join(offenders[:5])
        if len(offenders) > 5:
            preview += f", ... (+{len(offenders) - 5} more)"
        where = f" in {context}" if context else ""
        raise RuntimeError(
            f"Unmerged PEFT/LoRA adapters detected{where}: [{preview}]. "
            "Call merge_and_unload() before checkpoint export or packed C++/CUDA evaluation "
            "to prevent silently dropping 100% of LoRA ΔW."
        )


def merge_and_unload_smart_model(model: nn.Module, *, inplace: bool = True) -> nn.Module:
    """Merge and unload PEFT adapters into plain ``nn.Linear`` weights and assert clean result."""
    if not has_unmerged_peft_adapters(model):
        return model if inplace else copy.deepcopy(model)

    if not hasattr(model, "merge_and_unload") or not callable(model.merge_and_unload):
        assert_no_unmerged_peft_adapters(model, context="merge_and_unload_smart_model")

    target = model if inplace else copy.deepcopy(model)
    merged = target.merge_and_unload()
    assert_no_unmerged_peft_adapters(merged, context="merge_and_unload_smart_model")
    return merged


def is_peft_adapter_dir(path: str | os.PathLike[str]) -> bool:
    """Return True when ``path`` is a directory containing a PEFT ``adapter_config.json``."""
    p = Path(path)
    return p.is_dir() and (p / "adapter_config.json").is_file()


def read_peft_adapter_config(adapter_dir: str | os.PathLike[str]) -> dict[str, Any]:
    """Read ``adapter_config.json`` from a PEFT adapter directory."""
    cfg_path = Path(adapter_dir) / "adapter_config.json"
    with cfg_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_and_merge_smart_adapter(
    base_model: nn.Module,
    adapter_path: str | os.PathLike[str],
    *,
    device: Any = None,
) -> nn.Module:
    """Load a PEFT adapter onto ``base_model``, reject DoRA, and immediately ``merge_and_unload()``."""
    adapter_dir = Path(adapter_path)
    if (adapter_dir / "adapter_config.json").is_file():
        cfg = read_peft_adapter_config(adapter_dir)
        if cfg.get("use_dora", False):
            raise ValueError(
                f"Refusing to load DoRA adapter at {adapter_dir}: DoRA is forbidden for SMART."
            )

    peft = _import_peft()
    peft_model = peft.PeftModel.from_pretrained(base_model, str(adapter_dir))
    merged = merge_and_unload_smart_model(peft_model, inplace=True)
    if device is not None:
        merged = merged.to(device)
    merged.eval()
    assert_no_unmerged_peft_adapters(merged, context="load_and_merge_smart_adapter")
    return merged
