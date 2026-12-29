# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Shared-tensor-safe Safetensors checkpointing with legacy ``.pt`` fallback.

Handles real BehaviorBenchX weight structures that crash naive ``safetensors.torch.save_file``:
- Exact shared-memory aliases (e.g. SMART's 20 tied ``attn_prenorm_x_dst/src`` pairs and
  ``LSTMWrapper``'s ``cell.*`` / ``lstm.*_l0`` aliases) are deduplicated and stored in
  ``__metadata__["shared_aliases"]``, then restored with identical tensor identity/storage on load.
- Disjoint slices sharing an underlying flat storage buffer (e.g. cuDNN flattened LSTM weights
  in ``simple_ppo.pt`` and ``conditioned_ppo.pt``) or non-contiguous views are cloned into
  independent contiguous tensors.
- Every written ``.safetensors`` file embeds ``metadata["format"] = "pt"`` for ecosystem
  compatibility (Accelerate / HuggingFace tools).

Never use Safetensors for sparse zlib caches or ``dtype=object`` Python payloads.
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch


FORMAT_KEY = "format"
FORMAT_PT = "pt"
SHARED_ALIASES_KEY = "shared_aliases"
_JSON_META_KEYS = "_json_meta_keys"
_DEFAULT_INT_META_KEYS = frozenset({"epoch", "global_step", "update", "agent_step"})
_DEFAULT_JSON_META_KEYS = frozenset({"config", SHARED_ALIASES_KEY})


def is_safetensors_path(path: str | os.PathLike[str]) -> bool:
    """Return True when ``path`` uses the ``.safetensors`` extension."""
    return str(path).lower().endswith(".safetensors")


def companion_state_path(weights_path: str | os.PathLike[str]) -> Path:
    """Return the split resume-state sidecar path (``<stem>.state.pt``) for a weights file."""
    p = Path(weights_path)
    return p.with_suffix(".state.pt")


def _normalize_safetensors_device(device: str | int | torch.device) -> str:
    """Normalize a PyTorch device specifier into a Safetensors device string."""
    if isinstance(device, int):
        return f"cuda:{device}"
    if isinstance(device, torch.device):
        if device.type == "cuda":
            idx = device.index if device.index is not None else torch.cuda.current_device()
            return f"cuda:{idx}"
        return str(device)
    dev_str = str(device).strip()
    if dev_str == "cuda":
        if torch.cuda.is_available():
            return f"cuda:{torch.cuda.current_device()}"
        return "cpu"
    return dev_str


def _strip_key_prefixes(key: str, strip_prefixes: tuple[str, ...]) -> str:
    """Strip repeated leading wrapper prefixes (e.g. ``module.``, ``_orig_mod.``)."""
    if not strip_prefixes:
        return key
    out = key
    changed = True
    while changed:
        changed = False
        for prefix in strip_prefixes:
            if out.startswith(prefix):
                out = out[len(prefix) :]
                changed = True
    if "_orig_mod." in strip_prefixes and "._orig_mod." in out:
        out = out.replace("._orig_mod.", ".")
    return out


def dedup_shared_state_dict(
    state_dict: Mapping[str, Any],
    *,
    strip_prefixes: tuple[str, ...] = ("_orig_mod.",),
) -> tuple[dict[str, torch.Tensor], dict[str, str], list[str]]:
    """Prepare a state_dict for ``safetensors.torch.save_file``.

    Returns:
        ``(clean_tensors, exact_aliases, cloned_views)`` where:
        - ``clean_tensors`` contains contiguous CPU tensors with no shared storage.
        - ``exact_aliases`` maps ``alias_key -> canonical_key`` for exact shared-memory aliases.
        - ``cloned_views`` lists keys cloned due to shared underlying storage or non-contiguity.
    """
    seen_exact: dict[tuple[str, int | None, int, tuple[int, ...], tuple[int, ...], str, bool, bool, str], str] = {}
    seen_cpu_storage: set[int] = set()
    clean: dict[str, torch.Tensor] = {}
    exact_aliases: dict[str, str] = {}
    cloned_views: list[str] = []
    kept_refs: list[torch.Tensor] = []

    for raw_key, raw_val in state_dict.items():
        if not isinstance(raw_val, torch.Tensor):
            continue
        key = _strip_key_prefixes(str(raw_key), strip_prefixes)
        t = raw_val.detach()
        kept_refs.append(t)

        # Handle strip_prefixes key collision cleanly: discard stale alias/canonical mappings for `key`
        if key in exact_aliases:
            del exact_aliases[key]
        if key in clean:
            old_t = clean.pop(key)
            if old_t.numel() > 0:
                seen_cpu_storage.discard(old_t.untyped_storage().data_ptr())
            # Any prior alias pointing to the overwritten canonical `key` must be re-anchored or dropped
            reanchor_aliases = [ak for ak, ck in exact_aliases.items() if ck == key]
            if reanchor_aliases:
                new_canon = reanchor_aliases[0]
                del exact_aliases[new_canon]
                clean[new_canon] = old_t
                if old_t.numel() > 0:
                    seen_cpu_storage.add(old_t.untyped_storage().data_ptr())
                for ak in reanchor_aliases[1:]:
                    exact_aliases[ak] = new_canon
                for sig, ck in list(seen_exact.items()):
                    if ck == key:
                        seen_exact[sig] = new_canon
            else:
                for sig, ck in list(seen_exact.items()):
                    if ck == key:
                        del seen_exact[sig]

        # Check exact identity on the source device BEFORE moving to CPU so tied CUDA parameters
        # are deduplicated into exact_aliases rather than copied twice.
        if t.numel() > 0:
            src_sig = (
                t.device.type,
                t.device.index,
                t.data_ptr(),
                tuple(t.shape),
                tuple(t.stride()),
                str(t.dtype),
                bool(t.is_neg()),
                bool(t.is_conj()),
                str(t.layout),
            )
            if src_sig in seen_exact:
                exact_aliases[key] = seen_exact[src_sig]
                continue
            seen_exact[src_sig] = key

        t_cpu = t.cpu() if t.device.type != "cpu" else t
        if t_cpu.is_conj() or t_cpu.is_neg():
            t_cpu = t_cpu.resolve_conj().resolve_neg()
        cpu_storage_ptr = t_cpu.untyped_storage().data_ptr()
        needs_clone = (t_cpu.numel() > 0 and cpu_storage_ptr in seen_cpu_storage) or not t_cpu.is_contiguous()
        if needs_clone:
            clean[key] = t_cpu.contiguous().clone()
            cloned_views.append(key)
        else:
            if t_cpu.numel() > 0:
                seen_cpu_storage.add(cpu_storage_ptr)
            clean[key] = t_cpu

    return clean, exact_aliases, cloned_views


def restore_shared_state_dict(
    state_dict: dict[str, torch.Tensor],
    metadata: Mapping[str, str] | None,
) -> dict[str, torch.Tensor]:
    """Restore exact tensor aliases recorded in ``__metadata__["shared_aliases"]``."""
    if not metadata:
        return state_dict
    raw_aliases = metadata.get(SHARED_ALIASES_KEY)
    if not raw_aliases:
        return state_dict
    aliases = json.loads(raw_aliases) if isinstance(raw_aliases, str) else raw_aliases
    if isinstance(aliases, Mapping):
        for alias_key, canonical_key in aliases.items():
            if canonical_key in state_dict:
                state_dict[str(alias_key)] = state_dict[str(canonical_key)]
    return state_dict


def encode_checkpoint_metadata(
    metadata: Mapping[str, Any] | None,
    *,
    exact_aliases: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Encode checkpoint metadata into Safetensors string headers with ``format="pt"``."""
    encoded: dict[str, str] = {FORMAT_KEY: FORMAT_PT}
    json_keys: list[str] = []

    if metadata:
        for k, v in metadata.items():
            key = str(k)
            if key in (FORMAT_KEY, SHARED_ALIASES_KEY, _JSON_META_KEYS):
                continue
            if isinstance(v, str):
                encoded[key] = v
            else:
                encoded[key] = json.dumps(v, sort_keys=True)
                json_keys.append(key)

    if exact_aliases:
        encoded[SHARED_ALIASES_KEY] = json.dumps(dict(exact_aliases), sort_keys=True)

    if json_keys:
        encoded[_JSON_META_KEYS] = json.dumps(sorted(json_keys))

    return encoded


def decode_checkpoint_metadata(raw_metadata: Mapping[str, str] | None) -> dict[str, Any]:
    """Decode Safetensors string metadata back into structured Python values."""
    if not raw_metadata:
        return {}
    raw_json_keys = raw_metadata.get(_JSON_META_KEYS)
    explicit_json_keys: set[str] = set()
    if raw_json_keys:
        try:
            parsed_keys = json.loads(raw_json_keys)
            if isinstance(parsed_keys, list):
                explicit_json_keys = {str(k) for k in parsed_keys}
        except (TypeError, ValueError):
            explicit_json_keys = set()

    decoded: dict[str, Any] = {}
    for key, val in raw_metadata.items():
        if key == _JSON_META_KEYS:
            continue
        if key in explicit_json_keys or key in _DEFAULT_JSON_META_KEYS:
            try:
                decoded[key] = json.loads(val)
            except (TypeError, ValueError):
                decoded[key] = val
        elif key in _DEFAULT_INT_META_KEYS:
            try:
                decoded[key] = int(val)
            except (TypeError, ValueError):
                decoded[key] = val
        else:
            decoded[key] = val
    return decoded


def save_safetensors_shared(
    state_dict: Mapping[str, Any],
    path: str | os.PathLike[str],
    *,
    metadata: Mapping[str, Any] | None = None,
    strip_prefixes: tuple[str, ...] = ("_orig_mod.",),
) -> dict[str, Any]:
    """Atomically save a PyTorch state_dict to ``.safetensors`` handling shared tensors.

    Deduplicates exact aliases into ``__metadata__["shared_aliases"]``, clones disjoint slices
    of shared storages (e.g. cuDNN LSTM weights), and always writes ``metadata={"format": "pt"}``.
    """
    from safetensors.torch import save_file

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    clean, exact_aliases, cloned_views = dedup_shared_state_dict(
        state_dict,
        strip_prefixes=strip_prefixes,
    )
    encoded_meta = encode_checkpoint_metadata(metadata, exact_aliases=exact_aliases)

    tmp_path = out_path.with_name(
        f".{out_path.name}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}"
    )
    try:
        save_file(clean, str(tmp_path), metadata=encoded_meta)
        os.replace(tmp_path, out_path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    return {
        "path": str(out_path),
        "saved_tensors": len(clean),
        "exact_aliases": len(exact_aliases),
        "cloned_views": len(cloned_views),
        "metadata": encoded_meta,
    }


def load_safetensors_shared(
    path: str | os.PathLike[str],
    device: str | int | torch.device = "cpu",
    *,
    backend: str | None = None,
    return_metadata: bool = False,
) -> dict[str, torch.Tensor] | tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Load a ``.safetensors`` file and restore ``__metadata__["shared_aliases"]``.

    Uses ``backend="pread"`` by default on CUDA devices (fastest multi-hundred-tensor GPU load)
    and ``backend="mmap"`` on CPU unless explicitly overridden.
    """
    from safetensors import safe_open

    dev_str = _normalize_safetensors_device(device)
    resolved_backend = backend or ("pread" if dev_str.startswith("cuda") else "mmap")
    with safe_open(str(path), framework="pt", device=dev_str, backend=resolved_backend) as handle:
        raw_meta = handle.metadata() or {}
        tensors = handle.get_tensors()
    restore_shared_state_dict(tensors, raw_meta)
    if return_metadata:
        return tensors, raw_meta
    return tensors


def peek_checkpoint_metadata(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read checkpoint metadata without loading tensors for ``.safetensors`` files.

    Falls back to ``torch.load(..., map_location="cpu", weights_only=False)`` for legacy ``.pt`` files.
    """
    if is_safetensors_path(path):
        from safetensors import safe_open

        with safe_open(str(path), framework="pt", device="cpu") as handle:
            raw_meta = handle.metadata() or {}
        return decode_checkpoint_metadata(raw_meta)

    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, Mapping):
        return {}
    return {
        k: v
        for k, v in ckpt.items()
        if k not in ("model_state_dict", "state_dict", "optimizer_state_dict", "scheduler_state_dict", "scaler_state_dict")
    }


def load_weights_state_dict(
    path: str | os.PathLike[str],
    device: str | int | torch.device = "cpu",
    *,
    strip_prefixes: tuple[str, ...] = ("module.", "_orig_mod."),
    backend: str | None = None,
    weights_only: bool = False,
) -> dict[str, torch.Tensor]:
    """Load inference weights from ``.safetensors`` or legacy ``.pt`` checkpoints.

    Preserves exact ``0.0`` (``torch.equal=True``) parity and exact alias sharing for Safetensors.
    """
    if is_safetensors_path(path):
        state_dict = load_safetensors_shared(path, device=device, backend=backend)
    else:
        checkpoint = torch.load(str(path), map_location=device, weights_only=weights_only)
        if isinstance(checkpoint, Mapping) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif isinstance(checkpoint, Mapping) and "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

    if not strip_prefixes:
        return dict(state_dict)
    return {_strip_key_prefixes(str(k), strip_prefixes): v for k, v in state_dict.items()}


def load_smart_checkpoint(
    path: str | os.PathLike[str],
    device: str | int | torch.device = "cpu",
    *,
    backend: str | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Load SMART model weights and decoded metadata from ``.safetensors`` or legacy ``.pt``."""
    if is_safetensors_path(path):
        state_dict, raw_meta = load_safetensors_shared(
            path,
            device=device,
            backend=backend,
            return_metadata=True,
        )
        return state_dict, decode_checkpoint_metadata(raw_meta)

    ckpt = torch.load(str(path), map_location=device, weights_only=False)
    if isinstance(ckpt, Mapping) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
        meta = {
            k: v
            for k, v in ckpt.items()
            if k not in ("model_state_dict", "optimizer_state_dict", "scheduler_state_dict", "scaler_state_dict")
        }
        return state_dict, meta
    if isinstance(ckpt, Mapping):
        return dict(ckpt), {}
    raise TypeError(f"Unsupported SMART checkpoint payload type: {type(ckpt).__name__}")
