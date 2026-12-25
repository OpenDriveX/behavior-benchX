# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Unit tests for Stage 2 Wave 4 (P1) in behavior-benchX:

1. Unified Accelerate training in ``puffer_prediction.py`` (FP32 0.0 parity, BF16/grad-accum,
   RNG-preserving ``save_state``/``load_state`` with ``safe_serialization=True``, 2-rank gloo
   DDP ``no_sync()`` + cross-rank 0.0 parity + single-rank NaN-skip deadlock fix +
   ``wait_for_everyone()`` before ``end_training()`` + single rank-0 local Trackio writer with
   ``TRACKIO_HANDLE_SIGTERM=0``, preserving Wave 1 ``.safetensors`` ``format="pt"`` &
   ``shared_aliases``).
2. Direct ``PuffeRL`` patch (NO Accelerate): ``no_sync()`` during ``accumulate_minibatches``,
   ``CUDA_VISIBLE_DEVICES`` setup ordering before ``torch.cuda.set_device``, and AST zero-Accelerate guard.
3. Opt-in ``[peft]`` for SMART Phase 2 ``finetune``: 10 pure ``nn.Linear`` targets +
   ``modules_to_save=["head"]``, ``p.requires_grad`` filtering, unconditional ``use_dora=True``
   ``ValueError`` rejection, and mandatory ``merge_and_unload()`` + hard anti-drift guard on
   ``AttentionLayer.pack_eval_weights()``, ``_pack_cpu_r_weights()``, ``load_smart_model()``,
   ``SMARTPlanner``, and ``PufferPrediction.save_checkpoint()``.
4. Opt-in ``[kernels]`` for SMART training CE ONLY: ``"torch"`` default, ``"flash-attn-ops"``,
   and ``"liger"`` VRAM-saver mode (with graceful offline/CPU fallback vs strict-mode errors,
   parity check, missing-``peft``/missing-``kernels`` degraded imports, and AST redline guards).
"""

from __future__ import annotations

import ast
import contextlib
import copy
import json
import os
import random
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from torch.utils.data import DataLoader, Dataset

from pufferlib.checkpoints import FORMAT_KEY, FORMAT_PT, SHARED_ALIASES_KEY, peek_checkpoint_metadata
from pufferlib.prediction.puffer_prediction import (
    PufferPrediction,
    _resolve_finetune_peft_settings,
    _resolve_mixed_precision,
    build_prediction_accelerator,
    end_accelerator_training,
    load_config,
)
from pufferlib.prediction.smart.attention_layer import AttentionLayer
from pufferlib.prediction.smart.graph_data import Batch, HeteroData
from pufferlib.prediction.smart.peft_utils import (
    SMART_LORA_TARGET_MODULES,
    assert_no_unmerged_peft_adapters,
    build_smart_lora_config,
    has_unmerged_peft_adapters,
    is_peft_available,
    load_and_merge_smart_adapter,
    merge_and_unload_smart_model,
    resolve_non_linear_exclusions,
    validate_smart_peft_options,
)
from pufferlib.prediction.smart.prediction_model import SMART_CE_BACKENDS, PredictionModel, normalize_ce_backend


REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Helpers: synthetic SMART HeteroData / Batch & realistic in-test LoRA wrapper
# ---------------------------------------------------------------------------


def _make_synthetic_smart_scene(seed: int = 0, num_agents: int = 4, num_map: int = 12) -> HeteroData:
    """Create a valid self-contained SMART ``HeteroData`` graph for CPU training/eval tests."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    t_total = 91
    num_tokens = 18

    pos = torch.randn((num_agents, t_total, 2), generator=g) * 5.0
    heading = torch.randn((num_agents, t_total), generator=g) * 0.3
    vel = torch.randn((num_agents, t_total, 2), generator=g)
    valid = torch.ones((num_agents, t_total), dtype=torch.bool)
    atype = torch.zeros((num_agents,), dtype=torch.long)
    shape = torch.tensor([[[2.0, 4.5, 1.5]]], dtype=torch.float32).expand(num_agents, t_total, 3).clone()
    category = torch.full((num_agents,), 3, dtype=torch.long)
    category[0] = 5

    shift_idx = list(range(5, t_total, 5))
    tok_pos = pos[:, shift_idx, :].contiguous()
    tok_head = heading[:, shift_idx].contiguous()
    tok_idx = torch.randint(0, 2048, (num_agents, num_tokens), generator=g, dtype=torch.long)
    tok_valid = torch.ones((num_agents, num_tokens), dtype=torch.bool)

    pt_pos = torch.randn((num_map, 3), generator=g) * 8.0
    pt_pos[:, 2] = 0.0
    pt_orient = torch.randn((num_map,), generator=g) * 0.5
    pt_type = torch.full((num_map,), 4, dtype=torch.long)
    pt_pl_type = torch.zeros((num_map,), dtype=torch.long)
    pt_tok_idx = torch.randint(0, 1024, (num_map,), generator=g, dtype=torch.long)
    pt_poly = torch.arange(num_map, dtype=torch.long) // 4
    pt_valid = torch.ones((num_map,), dtype=torch.bool)
    pt_pred = torch.zeros((num_map,), dtype=torch.bool)
    pt_pred[1] = True
    pt_tgt = torch.zeros((num_map,), dtype=torch.bool)
    pt_tgt[2] = True

    data = HeteroData()
    data["agent"]["position"] = pos
    data["agent"]["heading"] = heading
    data["agent"]["velocity"] = vel
    data["agent"]["valid_mask"] = valid
    data["agent"]["type"] = atype
    data["agent"]["shape"] = shape
    data["agent"]["category"] = category
    data["agent"]["num_nodes"] = num_agents
    data["agent"]["av_index"] = 0
    data["agent"]["token_pos"] = tok_pos
    data["agent"]["token_heading"] = tok_head
    data["agent"]["token_idx"] = tok_idx
    data["agent"]["agent_valid_mask"] = tok_valid

    data["pt_token"]["position"] = pt_pos
    data["pt_token"]["orientation"] = pt_orient
    data["pt_token"]["type"] = pt_type
    data["pt_token"]["pl_type"] = pt_pl_type
    data["pt_token"]["token_idx"] = pt_tok_idx
    data["pt_token"]["polygon_idx"] = pt_poly
    data["pt_token"]["num_nodes"] = num_map
    data["pt_token"]["pt_valid_mask"] = pt_valid
    data["pt_token"]["pt_pred_mask"] = pt_pred
    data["pt_token"]["pt_target_mask"] = pt_tgt
    return data


def _make_small_smart_model(seed: int = 12, **extra_cfg) -> PredictionModel:
    torch.manual_seed(seed)
    cfg = {
        "hidden_dim": 32,
        "num_map_layers": 1,
        "num_agent_layers": 1,
        "num_heads": 2,
        "head_dim": 16,
        "num_freq_bands": 16,
        "dropout": 0.0,
        "hist_drop_prob": 0.0,
        "label_smoothing": 0.1,
        **extra_cfg,
    }
    return PredictionModel(cfg)


class _SimulatedLoraLinear(nn.Module):
    """Exact semantics of ``peft.tuners.lora.Linear`` (works even without optional ``peft`` installed).

    Exposes ``base_layer.weight`` via ``.weight`` property (the root cause of the silent 0.0740
    drift bug in ``pack_eval_weights()`` when unmerged!) while adding ``(lora_B @ lora_A) * scaling``
    inside ``forward()``.
    """

    def __init__(self, base: nn.Linear, r: int = 4, alpha: float = 8.0, seed: int = 17) -> None:
        super().__init__()
        self.base_layer = base
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)
        self.active_adapters = ["default"]
        self.scaling = alpha / r
        g = torch.Generator(device="cpu").manual_seed(seed)
        a_lin = nn.Linear(base.in_features, r, bias=False)
        b_lin = nn.Linear(r, base.out_features, bias=False)
        with torch.no_grad():
            a_lin.weight.copy_(torch.randn(a_lin.weight.shape, generator=g) * 0.2)
            b_lin.weight.copy_(torch.randn(b_lin.weight.shape, generator=g) * 0.2)
        self.lora_A = nn.ModuleDict({"default": a_lin})
        self.lora_B = nn.ModuleDict({"default": b_lin})

    @property
    def weight(self) -> torch.Tensor:
        return self.base_layer.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base_layer.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        delta = self.lora_B["default"](self.lora_A["default"](x)) * self.scaling
        return out + delta

    def merged_linear(self) -> nn.Linear:
        merged = copy.deepcopy(self.base_layer)
        with torch.no_grad():
            delta_w = (self.lora_B["default"].weight @ self.lora_A["default"].weight) * self.scaling
            merged.weight.add_(delta_w)
        merged.weight.requires_grad_(True)
        if merged.bias is not None:
            merged.bias.requires_grad_(True)
        return merged


class _SimulatedPeftWrapper(nn.Module):
    """Minimal PeftModel-like wrapper supporting ``merge_and_unload()`` & ``save_pretrained()``."""

    def __init__(self, model: nn.Module, targets: tuple[str, ...] = SMART_LORA_TARGET_MODULES) -> None:
        super().__init__()
        self.peft_config = {"default": {"r": 4, "lora_alpha": 8, "use_dora": False}}
        self.model = model
        self._wrapped_paths: list[str] = []
        # Freeze all base params except head / token_predict_head
        for name, p in self.model.named_parameters():
            is_head = (
                name == "head"
                or name.startswith("head.")
                or ".head." in name
                or "token_predict_head" in name
            )
            p.requires_grad_(is_head)

        seed_idx = 100
        for full_name, mod in list(self.model.named_modules()):
            if not isinstance(mod, nn.Linear):
                continue
            if any(full_name == t or full_name.endswith(f".{t}") for t in targets):
                parent_path, _, leaf = full_name.rpartition(".")
                parent = self.model.get_submodule(parent_path) if parent_path else self.model
                setattr(parent, leaf, _SimulatedLoraLinear(mod, r=4, alpha=8.0, seed=seed_idx))
                self._wrapped_paths.append(full_name)
                seed_idx += 1

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    def compute_loss(self, pred):
        return self.model.compute_loss(pred)

    def inference(self, *args, **kwargs):
        return self.model.inference(*args, **kwargs)

    def merge_and_unload(self) -> nn.Module:
        for full_name in list(self._wrapped_paths):
            parent_path, _, leaf = full_name.rpartition(".")
            parent = self.model.get_submodule(parent_path) if parent_path else self.model
            wrapped = getattr(parent, leaf)
            if isinstance(wrapped, _SimulatedLoraLinear):
                setattr(parent, leaf, wrapped.merged_linear())
        self._wrapped_paths.clear()
        return self.model

    def save_pretrained(self, save_dir: str, safe_serialization: bool = True) -> None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "adapter_config.json").write_text(
            json.dumps({"peft_type": "LORA", "r": 4, "lora_alpha": 8, "use_dora": False}),
            encoding="utf-8",
        )


class _SceneDataset(Dataset):
    def __init__(self, scenes: list[HeteroData]) -> None:
        self._scenes = scenes

    def __len__(self) -> int:
        return len(self._scenes)

    def __getitem__(self, idx: int) -> HeteroData:
        return self._scenes[idx]


def _collate_batch(items: list[HeteroData]) -> Batch:
    return Batch.from_data_list(items)


# ---------------------------------------------------------------------------
# 1. Dependency Hygiene & Degraded Imports (missing peft / missing kernels)
# ---------------------------------------------------------------------------


def test_pyproject_and_lockfile_opt_in_extras_and_zero_timm():
    """Verify [peft]/[kernels] are optional-dependencies, accelerate is locked, and zero timm exists."""
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    core_deps = pyproject["project"]["dependencies"]
    opt_deps = pyproject["project"]["optional-dependencies"]

    assert any(d.startswith("accelerate") for d in core_deps)
    assert all(not d.startswith(("peft", "kernels", "timm")) for d in core_deps)
    assert "peft" in opt_deps and any(d.startswith("peft") for d in opt_deps["peft"])
    assert "kernels" in opt_deps and any(d.startswith("kernels") for d in opt_deps["kernels"])

    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    pkgs = {p["name"]: p["version"] for p in lock["package"]}
    assert "timm" not in pkgs
    assert pkgs["omegaconf"] == "2.3.1"
    assert pkgs["hydra-core"] == "1.3.8"
    assert pkgs["nvidia-cuda-runtime"] == "13.2.86"
    assert pkgs["torch"].startswith("2.16.0")
    assert pkgs["accelerate"] == "1.16.0"
    assert pkgs["peft"] == "0.22.0"
    assert pkgs["kernels"] == "0.19.3"

    # Canonical registries only
    sources = {
        p["source"].get("registry") or p["source"].get("index")
        for p in lock["package"]
        if isinstance(p.get("source"), dict) and ("registry" in p["source"] or "index" in p["source"])
    }
    assert sources == {"https://pypi.org/simple", "https://download.pytorch.org/whl/cu132"}


def test_degraded_imports_without_peft_and_kernels():
    """Verify full import & default SMART training work with peft and kernels explicitly blocked."""
    script = """
import sys
import torch

# Explicitly block optional extras even if installed in an alternate environment
sys.modules["peft"] = None
sys.modules["kernels"] = None

import pufferlib
import pufferlib.pufferl
import pufferlib.planning.smart
import pufferlib.prediction.puffer_prediction as pp
from pufferlib.prediction.smart.attention_layer import AttentionLayer
from pufferlib.prediction.smart.prediction_model import PredictionModel
from pufferlib.prediction.smart.peft_utils import validate_smart_peft_options

# Default PredictionModel uses torch CE and runs without kernels
m = PredictionModel({
    "hidden_dim": 32,
    "num_map_layers": 1,
    "num_agent_layers": 1,
    "num_heads": 2,
    "head_dim": 16,
    "num_freq_bands": 16,
})
assert m.ce_backend == "torch"

# AttentionLayer pack_eval_weights works cleanly without peft
layer = AttentionLayer(32, 2, 16, 0.0, bipartite=False, has_pos_emb=True)
packed = layer.pack_eval_weights(mode="self")
assert len(packed) == 27

# DoRA rejection works even when peft is blocked
try:
    validate_smart_peft_options(use_dora=True)
    raise AssertionError("Expected ValueError for use_dora=True")
except ValueError:
    pass

# Default smart.ini loads cleanly with Wave 4 defaults
cfg = pp.load_config("config/prediction/smart.ini")
assert cfg["model"]["ce_backend"] == "torch"
assert cfg["finetune"]["use_peft"] == "false"
assert cfg["finetune"]["use_dora"] == "false"
print("DEGRADED_OK")
"""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HF_HUB_OFFLINE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    res = subprocess.run([sys.executable, "-c", script], env=env, check=True, capture_output=True, text=True)
    assert "DEGRADED_OK" in res.stdout


# ---------------------------------------------------------------------------
# 2. Deliverable 1: Accelerator Unification in puffer_prediction.py
# ---------------------------------------------------------------------------


def test_puffer_prediction_accelerator_fp32_exact_parity_and_batch_placement():
    """Verify exact 0.0 FP32 loss & parameter parity vs manual PyTorch loop on real SMART PredictionModel."""
    scenes = [_make_synthetic_smart_scene(seed=i) for i in range(4)]

    # Reference manual PyTorch FP32 training (identical DataLoader so RNG stream matches exactly)
    ref_loader = DataLoader(
        _SceneDataset(scenes),
        batch_size=2,
        shuffle=False,
        collate_fn=_collate_batch,
    )
    ref_model = _make_small_smart_model(seed=55)
    ref_opt = torch.optim.AdamW(ref_model.parameters(), lr=5e-4, weight_decay=0.01)
    ref_model.train()
    torch.manual_seed(777)
    ref_losses: list[float] = []
    for batch in ref_loader:
        ref_opt.zero_grad(set_to_none=True)
        pred = ref_model(batch)
        losses = ref_model.compute_loss(pred)
        loss = losses["loss"]
        loss.backward()
        nn.utils.clip_grad_norm_(ref_model.parameters(), 0.5)
        ref_opt.step()
        ref_losses.append(float(loss.detach().item()))
    ref_epoch_loss = sum(ref_losses) / len(ref_losses)

    # Accelerate-unified PufferPrediction FP32 training
    acc_model = _make_small_smart_model(seed=55)
    loader = DataLoader(
        _SceneDataset(scenes),
        batch_size=2,
        shuffle=False,
        collate_fn=_collate_batch,
    )
    cfg = {
        "train": {
            "learning_rate": "5e-4",
            "weight_decay": "0.01",
            "warmup_epochs": "0",
            "max_epochs": "10",
            "max_grad_norm": "0.5",
            "mixed_precision": "no",
            "gradient_accumulation_steps": "1",
        }
    }
    trainer = PufferPrediction(cfg, acc_model, train_loader=loader, val_loader=[], device="cpu")
    assert trainer.mixed_precision == "no"
    assert isinstance(trainer.optimizer, torch.optim.AdamW)

    torch.manual_seed(777)
    metrics = trainer.train_epoch()
    assert abs(metrics["train_loss"] - ref_epoch_loss) == 0.0

    max_param_diff = max(
        float((p_ref - p_acc).abs().max().item())
        for p_ref, p_acc in zip(ref_model.state_dict().values(), trainer.raw_model.state_dict().values())
    )
    assert max_param_diff == 0.0

    # Verify Accelerate send_to_device works natively on SMART Batch
    from accelerate.utils import send_to_device

    batch_sample = Batch.from_data_list(scenes[:2])
    moved = send_to_device(batch_sample.clone(), trainer.accelerator.device)
    assert moved["agent"]["position"].device == trainer.accelerator.device


def test_puffer_prediction_rng_save_load_state_exact_step2_resume(tmp_path: Path):
    """Verify Accelerator save_state/load_state (safe_serialization=True) restores RNG for 0.0 Step-2 diff."""
    # Stochastic model (uses dropout + random sampling) so RNG restoration is genuinely tested!
    scenes = [_make_synthetic_smart_scene(seed=10 + i) for i in range(4)]
    batch1 = Batch.from_data_list(scenes[:2])
    batch2 = Batch.from_data_list(scenes[2:])

    cfg = {
        "train": {
            "learning_rate": "5e-4",
            "weight_decay": "0.01",
            "warmup_epochs": "1",
            "max_epochs": "10",
            "max_grad_norm": "0.5",
            "mixed_precision": "no",
            "checkpoint_dir": str(tmp_path / "ckpts"),
        }
    }

    # Run A: Step 1 -> save_checkpoint (.safetensors + .accel_state) -> Step 2 (unseeded!)
    torch.manual_seed(77)
    np.random.seed(77)
    random.seed(77)
    model_a = _make_small_smart_model(seed=9, dropout=0.25, hist_drop_prob=0.2)
    trainer_a = PufferPrediction(cfg, model_a, train_loader=[batch1], val_loader=[], device="cpu")
    trainer_a.train_epoch()
    trainer_a.scheduler.step()

    ckpt_path = Path(trainer_a.save_checkpoint())
    assert ckpt_path.suffix == ".safetensors"
    assert ckpt_path.is_file()
    accel_dir = ckpt_path.with_suffix(".accel_state")
    assert accel_dir.is_dir()
    assert (accel_dir / "model.safetensors").is_file()
    assert (accel_dir / "random_states_0.pkl").is_file()

    # Verify inference .safetensors preserves Wave 1 format="pt" & __metadata__["shared_aliases"]
    with safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
        header = f.metadata() or {}
    assert header[FORMAT_KEY] == FORMAT_PT
    aliases = json.loads(header[SHARED_ALIASES_KEY])
    assert len(aliases) >= 4  # SMART tied attn_prenorm_x_dst/src pairs preserved
    peeked = peek_checkpoint_metadata(ckpt_path)
    assert peeked["epoch"] == 1

    # Unseeded Step 2 on Trainer A (relies on post-Step-1 RNG state)
    trainer_a.train_loader = [batch2]
    m_a2 = trainer_a.train_epoch()
    sd_a2 = {k: v.detach().clone() for k, v in trainer_a.raw_model.state_dict().items()}

    # Scramble all global RNGs before resuming Trainer B!
    torch.manual_seed(99999)
    np.random.seed(99999)
    random.seed(99999)
    _ = torch.rand(128)

    # Run B: fresh model -> load_checkpoint (restores weights + opt + sched + RNG!) -> unseeded Step 2
    model_b = _make_small_smart_model(seed=999, dropout=0.25, hist_drop_prob=0.2)
    trainer_b = PufferPrediction(cfg, model_b, train_loader=[batch2], val_loader=[], device="cpu")
    trainer_b.load_checkpoint(str(ckpt_path))
    assert trainer_b.epoch == 1
    # Tied prenorm pointer identity preserved after Accelerate load_state
    pt_layer = trainer_b.raw_model.encoder.map_encoder.pt2pt_layers[0]
    assert pt_layer.attn_prenorm_x_dst.weight.data_ptr() == pt_layer.attn_prenorm_x_src.weight.data_ptr()

    m_b2 = trainer_b.train_epoch()
    assert abs(m_a2["train_loss"] - m_b2["train_loss"]) == 0.0
    for k, ref_t in sd_a2.items():
        assert torch.equal(trainer_b.raw_model.state_dict()[k], ref_t), f"Step-2 resume mismatch on {k}"


def test_puffer_prediction_mixed_precision_config_and_end_training_order():
    """Verify BF16/FP16 config resolution and wait_for_everyone() BEFORE end_training()."""
    assert _resolve_mixed_precision({"mixed_precision": "bf16"}, cpu=False) == "bf16"
    assert _resolve_mixed_precision({"mixed_precision": "fp16"}, cpu=False) == "fp16"
    assert _resolve_mixed_precision({"mixed_precision": "fp16"}, cpu=True) == "no"
    assert _resolve_mixed_precision({"mixed_precision": "no"}, cpu=False) == "no"
    assert _resolve_mixed_precision({"use_amp": "false"}, cpu=False) == "no"
    with pytest.raises(ValueError, match="mixed_precision"):
        _resolve_mixed_precision({"mixed_precision": "int4"}, cpu=False)

    # Verify end_accelerator_training calls wait_for_everyone() strictly BEFORE end_training()
    events: list[str] = []

    class _FakeAccel:
        def wait_for_everyone(self) -> None:
            events.append("wait_for_everyone")

        def end_training(self) -> None:
            events.append("end_training")

    end_accelerator_training(_FakeAccel())
    assert events == ["wait_for_everyone", "end_training"]

    # Verify build_prediction_accelerator never attaches a dual Trackio tracker (log_with is None)
    acc = build_prediction_accelerator(
        {"train": {"mixed_precision": "bf16", "gradient_accumulation_steps": "2"}},
        device="cpu",
    )
    assert acc.mixed_precision == "bf16"
    assert acc.gradient_accumulation_steps == 2
    assert acc.log_with == []


def test_puffer_prediction_2rank_gloo_ddp_nosync_nan_guard_and_trackio(tmp_path: Path):
    """Real 2-rank CPU gloo DDP test verifying no_sync, 0.0 rank parity, NaN deadlock fix, and TRACKIO_HANDLE_SIGTERM=0."""
    out_json = tmp_path / "ddp_verify.json"
    trackio_dir = tmp_path / "trackio_ddp"
    script_path = tmp_path / "run_ddp_check.py"
    script_path.write_text(
        f"""
import json
import os
import sys
from pathlib import Path
import torch
import torch.nn as nn

from pufferlib.prediction.puffer_prediction import (
    PufferPrediction,
    _finish_rank0_trackio,
    _init_rank0_trackio,
    build_prediction_accelerator,
    end_accelerator_training,
)

class _ToyPredModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
        self.unused_head = nn.Linear(16, 2)  # tests find_unused_parameters=True

    def forward(self, batch):
        x, y, inject_nan = batch
        logits = self.net(x)
        return {{"logits": logits, "y": y, "inject_nan": inject_nan}}

    def compute_loss(self, pred):
        loss = nn.functional.cross_entropy(pred["logits"], pred["y"])
        if pred["inject_nan"]:
            loss = loss * float("nan")
        acc = (pred["logits"].argmax(dim=-1) == pred["y"]).float().mean()
        return {{
            "loss": loss,
            "agent_cls_loss": loss,
            "map_cls_loss": torch.tensor(0.0, device=loss.device),
            "agent_accuracy": acc,
        }}

cfg = {{
    "train": {{
        "learning_rate": "1e-2",
        "weight_decay": "0.0",
        "warmup_epochs": "1",
        "max_epochs": "5",
        "max_grad_norm": "1.0",
        "mixed_precision": "no",
        "gradient_accumulation_steps": "2",
        "checkpoint_dir": {str(tmp_path / "ddp_ckpts")!r},
    }}
}}

accelerator = build_prediction_accelerator(cfg, device="cpu")
assert accelerator.num_processes == 2

# Single rank-0 local Trackio writer + TRACKIO_HANDLE_SIGTERM=0 under DDP
os.environ.pop("TRACKIO_HANDLE_SIGTERM", None)
prev_env_dir = os.environ.get("TRACKIO_DIR")
run, prev_tr_state = _init_rank0_trackio(
    accelerator=accelerator,
    project="bbx-w4-ddp-test",
    name="ddp-run",
    config={{"world_size": accelerator.num_processes}},
    trackio_dir={str(trackio_dir)!r},
)
if accelerator.is_main_process:
    assert run is not None
    assert os.environ.get("TRACKIO_HANDLE_SIGTERM") == "0"
else:
    assert run is None

torch.manual_seed(42)
model = _ToyPredModel()

# Build 4 microbatches (ga=2 -> sync trace [False, True, False, True])
# Plus 1 batch where ONLY rank 1 injects NaN (verifies zero DDP deadlock!)
rank = accelerator.process_index
g = torch.Generator().manual_seed(100 + rank)
batches = [
    (torch.randn(4, 8, generator=g), torch.randint(0, 4, (4,), generator=g), False)
    for _ in range(4)
]
batches.append((torch.randn(4, 8, generator=g), torch.randint(0, 4, (4,), generator=g), rank == 1))

trainer = PufferPrediction(cfg, model, train_loader=batches, val_loader=[], device="cpu", wandb_run=run, accelerator=accelerator)

sync_trace = []
orig_backward = trainer.accelerator.backward
def _tracked_backward(loss, **kwargs):
    sync_trace.append(bool(trainer.accelerator.sync_gradients))
    return orig_backward(loss, **kwargs)
trainer.accelerator.backward = _tracked_backward

metrics = trainer.train_epoch()
assert metrics["nan_batches"] == 1, f"Expected 1 synchronized NaN skip, got {{metrics}}"
assert sync_trace == [False, True, False, True], f"Unexpected sync trace: {{sync_trace}}"

# Verify cross-rank parameter diff == 0.0
flat_params = torch.cat([p.detach().reshape(-1) for p in trainer.raw_model.parameters()])
gathered = accelerator.gather(flat_params.unsqueeze(0))
cross_rank_diff = float((gathered[0] - gathered[1]).abs().max().item())
assert cross_rank_diff == 0.0, f"Cross-rank param mismatch: {{cross_rank_diff}}"

# Collective checkpoint save (all ranks participate)
ckpt_path = trainer.save_checkpoint()

if accelerator.is_main_process:
    if run is not None:
        run.log({{"loss": metrics["train_loss"]}})
    _finish_rank0_trackio(accelerator, run, prev_tr_state)
    assert os.environ.get("TRACKIO_DIR") == prev_env_dir
    Path({str(out_json)!r}).write_text(json.dumps({{
        "num_processes": accelerator.num_processes,
        "sync_trace": sync_trace,
        "nan_batches": metrics["nan_batches"],
        "cross_rank_diff": cross_rank_diff,
        "ckpt_exists": Path(ckpt_path).is_file(),
        "sigterm_env": os.environ.get("TRACKIO_HANDLE_SIGTERM"),
    }}))

# Must call wait_for_everyone() BEFORE end_training() (Accelerate v1.16 destroys pg)
end_accelerator_training(accelerator)
assert not torch.distributed.is_initialized()
""",
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["ACCELERATE_USE_CPU"] = "true"
    env["OMP_NUM_THREADS"] = "2"
    env["HF_HUB_OFFLINE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    torchrun = Path(sys.executable).with_name("torchrun")
    subprocess.run(
        [str(torchrun), "--standalone", "--nproc_per_node=2", str(script_path)],
        env=env,
        check=True,
        timeout=90,
    )
    res = json.loads(out_json.read_text(encoding="utf-8"))
    assert res["num_processes"] == 2
    assert res["sync_trace"] == [False, True, False, True]
    assert res["nan_batches"] == 1
    assert res["cross_rank_diff"] == 0.0
    assert res["ckpt_exists"] is True
    assert res["sigterm_env"] == "0"
    assert len(list(trackio_dir.glob("*.db"))) == 1


# ---------------------------------------------------------------------------
# 3. Deliverable 2: Direct PuffeRL Patch (NO Accelerate)
# ---------------------------------------------------------------------------


def test_pufferl_zero_accelerate_and_no_init_empty_weights_ast_guard():
    """Verify PuffeRL has ZERO Accelerate imports/refs and zero init_empty_weights in behavior-benchX."""
    pufferl_src = (REPO_ROOT / "src" / "pufferlib" / "pufferl.py").read_text(encoding="utf-8")
    tree = ast.parse(pufferl_src, filename="pufferl.py")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not (alias.name == "accelerate" or alias.name.startswith("accelerate.")), (
                    f"Forbidden accelerate import in pufferl.py:{node.lineno}"
                )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not (mod == "accelerate" or mod.startswith("accelerate.")), (
                f"Forbidden accelerate import in pufferl.py:{node.lineno}"
            )
    assert "Accelerator(" not in pufferl_src

    # Redline: NEVER use init_empty_weights on <5M small models in behavior-benchX
    for py_file in (REPO_ROOT / "src" / "pufferlib").rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "init_empty_weights" not in text, f"Forbidden init_empty_weights in {py_file}"


def test_pufferl_no_sync_during_accumulate_minibatches_and_cuda_visible_devices_ordering():
    """Verify PuffeRL uses policy.no_sync() on non-final microbatches and orders CUDA_VISIBLE_DEVICES before set_device."""
    from pufferlib.pufferl import PuffeRL, _configure_ddp_cuda_device

    # 1. Verify _configure_ddp_cuda_device sets CUDA_VISIBLE_DEVICES BEFORE torch.cuda.set_device
    call_log: list[tuple[str, str | int | None]] = []

    class _TrackedEnv(dict):
        def __setitem__(self, key, value):
            call_log.append(("set_env", f"{key}={value}"))
            super().__setitem__(key, value)

    def _fake_set_device(idx: int) -> None:
        call_log.append(("set_device", idx))

    env_unset = _TrackedEnv()
    dev = _configure_ddp_cuda_device(
        local_rank=2,
        env=env_unset,
        cuda_is_initialized=False,
        cuda_is_available=True,
        set_device_fn=_fake_set_device,
    )
    assert dev == 0
    assert env_unset["CUDA_VISIBLE_DEVICES"] == "2"
    assert call_log == [("set_env", "CUDA_VISIBLE_DEVICES=2"), ("set_device", 0)]

    # Scheduler mask CUDA_VISIBLE_DEVICES="2,3" with local_rank=1 selects physical GPU "3" -> logical 0
    call_log.clear()
    env_masked = _TrackedEnv({"CUDA_VISIBLE_DEVICES": "2,3"})
    dev2 = _configure_ddp_cuda_device(
        local_rank=1,
        env=env_masked,
        cuda_is_initialized=False,
        cuda_is_available=True,
        set_device_fn=_fake_set_device,
    )
    assert dev2 == 0
    assert env_masked["CUDA_VISIBLE_DEVICES"] == "3"
    assert call_log == [("set_env", "CUDA_VISIBLE_DEVICES=3"), ("set_device", 0)]

    # Empty CUDA_VISIBLE_DEVICES="" never touches any GPU
    call_log.clear()
    env_cpu = _TrackedEnv({"CUDA_VISIBLE_DEVICES": ""})
    dev_cpu = _configure_ddp_cuda_device(
        local_rank=0,
        env=env_cpu,
        cuda_is_initialized=False,
        cuda_is_available=True,
        set_device_fn=_fake_set_device,
    )
    assert dev_cpu == 0
    assert env_cpu["CUDA_VISIBLE_DEVICES"] == ""
    assert call_log == []

    # 2. Verify PuffeRL._policy_sync_context invokes policy.no_sync() on non-sync microbatches
    events: list[str] = []

    class _FakeDDPPolicy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(4, 2)

        @contextlib.contextmanager
        def no_sync(self):
            events.append("enter_no_sync")
            try:
                yield
            finally:
                events.append("exit_no_sync")

    stub = object.__new__(PuffeRL)
    stub.policy = _FakeDDPPolicy()
    stub.accumulate_minibatches = 4
    stub.total_minibatches = 4

    sync_flags: list[bool] = []
    for mb in range(stub.total_minibatches):
        should_sync = (
            stub.accumulate_minibatches <= 1
            or ((mb + 1) % stub.accumulate_minibatches == 0)
            or (mb + 1 == stub.total_minibatches)
        )
        sync_flags.append(should_sync)
        with stub._policy_sync_context(should_sync):
            events.append(f"mb_{mb}")

    assert sync_flags == [False, False, False, True]
    assert events == [
        "enter_no_sync",
        "mb_0",
        "exit_no_sync",
        "enter_no_sync",
        "mb_1",
        "exit_no_sync",
        "enter_no_sync",
        "mb_2",
        "exit_no_sync",
        "mb_3",
    ]

    # Also verify compiled DDP wrapper (`_orig_mod`) is unwrapped to call no_sync()
    events.clear()
    stub.policy = SimpleNamespace(_orig_mod=_FakeDDPPolicy())
    with stub._policy_sync_context(False):
        events.append("compiled_mb")
    assert events == ["enter_no_sync", "compiled_mb", "exit_no_sync"]


# ---------------------------------------------------------------------------
# 4. Deliverable 3: Opt-in [peft] for SMART Phase 2 finetune + anti-drift guard
# ---------------------------------------------------------------------------


def test_smart_peft_dora_rejection_targets_and_optimizer_requires_grad_filter():
    """Verify DoRA is unconditionally rejected, target list matches 10 pure Linears, and optimizer filters requires_grad."""
    assert list(SMART_LORA_TARGET_MODULES) == [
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
    ]

    # DoRA MUST raise ValueError in every entrypoint
    with pytest.raises(ValueError, match="DoRA"):
        validate_smart_peft_options(use_dora=True)
    with pytest.raises(ValueError, match="DoRA"):
        validate_smart_peft_options(peft_method="dora")
    with pytest.raises(ValueError, match="DoRA"):
        build_smart_lora_config(use_dora=True)
    with pytest.raises(ValueError, match="DoRA"):
        _resolve_finetune_peft_settings({"use_peft": "true", "use_dora": "true"})
    with pytest.raises(ValueError, match="DoRA"):
        _resolve_finetune_peft_settings({"use_peft": "false", "use_dora": "false"}, args=SimpleNamespace(use_dora=True))
    with pytest.raises(ValueError, match="DoRA"):
        _resolve_finetune_peft_settings({"use_peft": "true", "peft_method": "dora"})

    # Valid LoRA and rsLoRA config parsing
    lora_s = _resolve_finetune_peft_settings({"use_peft": "true", "peft_method": "lora", "lora_r": "8"})
    assert lora_s["enabled"] is True and lora_s["use_rslora"] is False and lora_s["use_dora"] is False
    rslora_s = _resolve_finetune_peft_settings({"use_peft": "true", "peft_method": "rslora", "lora_r": "8"})
    assert rslora_s["enabled"] is True and rslora_s["use_rslora"] is True and rslora_s["use_dora"] is False

    # Optimizer in PufferPrediction filters p.requires_grad (excludes frozen base weights!)
    base = _make_small_smart_model(seed=31)
    # Non-Linear name collisions (FourierEmbedding.to_out nn.Sequential) are automatically excluded
    non_lin_excl = resolve_non_linear_exclusions(base, SMART_LORA_TARGET_MODULES)
    assert non_lin_excl is not None and len(non_lin_excl) == 5
    assert all(name.endswith(".to_out") for name in non_lin_excl)

    wrapped = _SimulatedPeftWrapper(base)
    total_params = sum(p.numel() for p in wrapped.parameters())
    trainable_params = sum(p.numel() for p in wrapped.parameters() if p.requires_grad)
    assert 0 < trainable_params < total_params

    trainer = PufferPrediction(
        {"train": {"learning_rate": "1e-4", "weight_decay": "0.01", "warmup_epochs": "1", "max_epochs": "5"}},
        wrapped,
        train_loader=[],
        val_loader=[],
        device="cpu",
    )
    opt_params = sum(p.numel() for g in trainer.optimizer.param_groups for p in g["params"])
    assert opt_params == trainable_params


def test_smart_lora_pack_eval_weights_and_export_anti_drift_guard(tmp_path: Path):
    """Verify unmerged LoRA is hard-blocked on pack_eval_weights/eval/export and merge_and_unload matches <= 1e-5."""
    torch.manual_seed(42)
    base_layer = AttentionLayer(32, 2, 16, 0.0, bipartite=False, has_pos_emb=True).eval()
    base_packed_qkvgs = base_layer.pack_eval_weights(mode="self")[25].clone()

    class _SingleLayerModel(nn.Module):
        def __init__(self, layer: AttentionLayer) -> None:
            super().__init__()
            self.layer = layer
            self.head = nn.Linear(32, 16)

        def forward(self, x: torch.Tensor, r: torch.Tensor, ei: torch.Tensor) -> torch.Tensor:
            return self.head(self.layer(x, r, ei))

    model = _SingleLayerModel(copy.deepcopy(base_layer)).eval()
    peft_model = _SimulatedPeftWrapper(model).eval()
    assert has_unmerged_peft_adapters(peft_model)

    x = torch.randn(12, 32)
    r = torch.randn(24, 32)
    ei = torch.randint(0, 12, (2, 24))

    with torch.no_grad():
        unmerged_out = peft_model(x, r, ei).clone()

    # 1. Hard assertion guard on AttentionLayer.pack_eval_weights() & _pack_cpu_r_weights()
    with pytest.raises(RuntimeError, match="merge_and_unload"):
        peft_model.model.layer.pack_eval_weights(mode="self")
    with pytest.raises(RuntimeError, match="merge_and_unload"):
        peft_model.model.layer._pack_cpu_r_weights()

    # 2. Hard assertion guard on SMARTPlanner.__init__ when given unmerged PEFT model directly
    from pufferlib.planning.smart import SMARTConfig, SMARTPlanner

    with pytest.raises(RuntimeError, match="merge_and_unload"):
        SMARTPlanner(
            env=None,
            agent_idx=0,
            action_lb=np.array([-4.0, -0.5], dtype=np.float32),
            action_ub=np.array([4.0, 0.5], dtype=np.float32),
            config=SMARTConfig(device="cpu"),
            model=peft_model,
        )

    # 3. Hard assertion guard on assert_no_unmerged_peft_adapters & DoRA adapter_config rejection
    with pytest.raises(RuntimeError, match="merge_and_unload"):
        assert_no_unmerged_peft_adapters(peft_model, context="unit_test")
    dora_dir = tmp_path / "dora_adapter_rejected"
    dora_dir.mkdir(parents=True, exist_ok=True)
    (dora_dir / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "use_dora": True, "r": 8}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="DoRA"):
        load_and_merge_smart_adapter(copy.deepcopy(model), dora_dir)

    # 4. PufferPrediction.save_checkpoint() automatically merges copy into .safetensors (preserving 100% ΔW)
    ckpt_path = tmp_path / "smart_lora_export.safetensors"
    trainer = PufferPrediction(
        {"train": {"learning_rate": "1e-4", "weight_decay": "0.01", "warmup_epochs": "1", "max_epochs": "5"}},
        copy.deepcopy(peft_model),
        train_loader=[],
        val_loader=[],
        device="cpu",
    )
    trainer.save_checkpoint(str(ckpt_path), save_accel_state=False)
    assert ckpt_path.is_file()
    assert ckpt_path.with_suffix(".adapter").is_dir()
    with safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
        exported_keys = list(f.keys())
    assert all("lora_A" not in k and "lora_B" not in k for k in exported_keys)

    # 5. After mandatory merge_and_unload(), pack_eval_weights() succeeds with non-zero ΔW and <= 1e-5 parity
    merged = merge_and_unload_smart_model(peft_model, inplace=False).eval()
    assert not has_unmerged_peft_adapters(merged)
    assert_no_unmerged_peft_adapters(merged, context="post_merge")

    merged_packed_qkvgs = merged.layer.pack_eval_weights(mode="self")[25]
    delta_vs_base = float((merged_packed_qkvgs - base_packed_qkvgs).abs().max().item())
    assert delta_vs_base > 1e-2, f"Expected merged ΔW in packed weights, got {delta_vs_base}"

    with torch.no_grad():
        merged_out = merged(x, r, ei)
    merge_err = float((merged_out - unmerged_out).abs().max().item())
    assert merge_err <= 1e-5, f"Merged vs unmerged parity exceeded 1e-5: {merge_err}"

    # 6. If real peft is installed, also test real LoraConfig + get_peft_model + merge_and_unload
    if is_peft_available():
        from pufferlib.prediction.smart.peft_utils import apply_smart_lora

        real_peft = apply_smart_lora(_SingleLayerModel(copy.deepcopy(base_layer)), r=4, lora_alpha=8, use_rslora=True)
        with pytest.raises(RuntimeError, match="merge_and_unload"):
            real_peft.base_model.model.layer.pack_eval_weights(mode="self")
        real_merged = merge_and_unload_smart_model(real_peft, inplace=True)
        assert not has_unmerged_peft_adapters(real_merged)
        assert len(real_merged.layer.pack_eval_weights(mode="self")) == 27


# ---------------------------------------------------------------------------
# 5. Deliverable 4: Opt-in [kernels] for SMART Training CE ONLY + AST Guards
# ---------------------------------------------------------------------------


def test_smart_ce_backend_selection_fallback_strict_and_parity():
    """Verify SMART CE backend selection ('torch', 'flash-attn-ops', 'liger'), fallback, strict mode, and 0.0 parity."""
    assert SMART_CE_BACKENDS == ("torch", "flash-attn-ops", "liger")
    assert normalize_ce_backend(None) == "torch"
    assert normalize_ce_backend("flash_attn_ops") == "flash-attn-ops"
    assert normalize_ce_backend("liger-kernels") == "liger"
    with pytest.raises(ValueError, match="ce_backend"):
        normalize_ce_backend("cut-cross-entropy")

    scene = _make_synthetic_smart_scene(seed=7)
    batch = Batch.from_data_list([scene])

    # 1. Default "torch" backend runs cleanly with zero kernels dependency
    m_torch = _make_small_smart_model(seed=19, ce_backend="torch")
    m_torch.train()
    pred_ref = m_torch(batch.clone())
    out_ref = m_torch.compute_loss(pred_ref)
    assert m_torch._last_ce_backend_used == "torch"

    # 2. Graceful fallback (strict=False) on CPU / missing kernels for both flash-attn-ops & liger
    for backend in ("flash-attn-ops", "liger"):
        m_fb = _make_small_smart_model(seed=19, ce_backend=backend, ce_kernel_strict=False)
        m_fb.train()
        pred_fb = m_fb(batch.clone())
        out_fb = m_fb.compute_loss(pred_fb)
        assert m_fb._last_ce_backend_used == "torch"
        assert m_fb._last_ce_fallback_reason is not None
        assert torch.equal(out_fb["loss"], out_ref["loss"])
        assert torch.equal(out_fb["agent_accuracy"], out_ref["agent_accuracy"])

    # 3. Strict mode (strict=True) raises clear RuntimeError on CPU / unavailable kernel
    for backend in ("flash-attn-ops", "liger"):
        m_strict = _make_small_smart_model(seed=19, ce_backend=backend, ce_kernel_strict=True)
        m_strict.train()
        pred_s = m_strict(batch.clone())
        with pytest.raises((RuntimeError, ImportError)):
            m_strict.compute_loss(pred_s)

    # 4. Enabled path verification with exact-signature reference kernels (flash-attn-ops & liger)
    fa_calls: list[dict] = []

    def _mock_fa_ops_ce(logits: torch.Tensor, targets: torch.Tensor, label_smoothing: float = 0.0):
        fa_calls.append({"shape": tuple(logits.shape), "ls": label_smoothing})
        per_row = F.cross_entropy(logits, targets, label_smoothing=label_smoothing, reduction="none")
        return per_row, torch.zeros_like(per_row)

    m_fa = _make_small_smart_model(seed=19, ce_backend="flash-attn-ops")
    m_fa._ce_kernel_override = _mock_fa_ops_ce
    m_fa.train()
    pred_fa = m_fa(batch.clone())
    out_fa = m_fa.compute_loss(pred_fa)
    assert m_fa._last_ce_backend_used == "flash-attn-ops"
    assert len(fa_calls) == 1 and fa_calls[0]["ls"] == pytest.approx(0.1)
    assert abs(float(out_fa["loss"].item()) - float(out_ref["loss"].item())) <= 1e-6

    liger_calls: list[dict] = []

    def _mock_liger_fused_linear_ce(
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
        reduction: str = "mean",
    ):
        liger_calls.append({"h_shape": tuple(hidden.shape), "w_shape": tuple(weight.shape), "ls": label_smoothing})
        logits = F.linear(hidden, weight, bias)
        return F.cross_entropy(logits, targets, label_smoothing=label_smoothing, reduction=reduction)

    m_liger = _make_small_smart_model(seed=19, ce_backend="liger")
    m_liger._ce_kernel_override = _mock_liger_fused_linear_ce
    m_liger.train()
    pred_liger = m_liger(batch.clone())
    # VRAM-saver mode skips materializing full (N, T, 2048) next_token_prob tensor!
    assert pred_liger["next_token_prob"] is None
    out_liger = m_liger.compute_loss(pred_liger)
    assert m_liger._last_ce_backend_used == "liger"
    assert len(liger_calls) == 1 and liger_calls[0]["w_shape"] == (2048, 32)
    assert abs(float(out_liger["loss"].item()) - float(out_ref["loss"].item())) <= 1e-6
    assert torch.equal(out_liger["agent_accuracy"], out_ref["agent_accuracy"])
    out_liger["loss"].backward()
    assert m_liger.encoder.agent_encoder.token_predict_head.mlp[3].weight.grad is not None


def test_kernels_redline_ast_guard_no_kernels_in_ln_drivegameformer_or_cu():
    """Verify HF kernels are strictly confined to SMART training CE (zero usage in LN, DriveGameFormer, .cu)."""
    forbidden_py = (
        REPO_ROOT / "src" / "pufferlib" / "prediction" / "smart" / "attention_layer.py",
        REPO_ROOT / "src" / "pufferlib" / "ocean" / "torch.py",
        REPO_ROOT / "src" / "pufferlib" / "pufferl.py",
        REPO_ROOT / "src" / "pufferlib" / "models.py",
    )
    for py_path in forbidden_py:
        src = py_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "kernels" and not alias.name.startswith("kernels."), (
                        f"Forbidden kernels import in {py_path}:{node.lineno}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != "kernels" and not mod.startswith("kernels."), (
                    f"Forbidden kernels import in {py_path}:{node.lineno}"
                )
        assert "layer_norm_fn" not in src
        assert "flash-attn2" not in src
        assert "get_kernel(" not in src

    # Ensure custom CUDA kernels remain untouched and free of HF kernels references
    for cu_path in (REPO_ROOT / "csrc").rglob("*.cu"):
        cu_text = cu_path.read_text(encoding="utf-8", errors="ignore")
        assert "kernels-community" not in cu_text
        assert "liger_fused_linear_cross_entropy" not in cu_text
    assert (REPO_ROOT / "csrc" / "extensions" / "cuda" / "smart_ops.cu").is_file()
    assert (REPO_ROOT / "csrc" / "extensions" / "cuda" / "wosac_ops.cu").is_file()
    assert (REPO_ROOT / "csrc" / "extensions" / "cuda" / "pufferlib.cu").is_file()
    assert (REPO_ROOT / "src" / "pufferlib" / "config" / "prediction" / "smart.ini").is_file()
    cfg = load_config("config/prediction/smart.ini")
    assert cfg["model"]["ce_backend"] == "torch"
