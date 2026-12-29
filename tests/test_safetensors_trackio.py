# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Unit tests for Stage 2 Wave 1: Safetensors shared-alias checkpoints & Trackio 0.47.1 hardening."""

from __future__ import annotations

import ast
import gc
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file as raw_save_file

from pufferlib.checkpoints import (
    FORMAT_KEY,
    FORMAT_PT,
    SHARED_ALIASES_KEY,
    companion_state_path,
    load_safetensors_shared,
    load_smart_checkpoint,
    load_weights_state_dict,
    peek_checkpoint_metadata,
    save_safetensors_shared,
)
from pufferlib.tracking import init_trackio_local, sync_trackio_dir, unlink_quietly, validate_local_only_trackio


REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_flat_storage_lstm_state_dict() -> dict[str, torch.Tensor]:
    """Build a real-shape cuDNN-style flat-storage LSTM + aliased LSTMCell state dict."""
    torch.manual_seed(11)
    total = 1024 * 256 + 1024 * 256 + 1024 + 1024
    flat = torch.randn(total, dtype=torch.float32)
    off = 0
    w_ih = flat[off : off + 1024 * 256].view(1024, 256)
    off += 1024 * 256
    w_hh = flat[off : off + 1024 * 256].view(1024, 256)
    off += 1024 * 256
    b_ih = flat[off : off + 1024]
    off += 1024
    b_hh = flat[off : off + 1024]

    return {
        "policy.encoder.weight": torch.randn(64, 16),
        "policy.encoder.bias": torch.randn(64),
        "lstm.weight_ih_l0": w_ih,
        "lstm.weight_hh_l0": w_hh,
        "lstm.bias_ih_l0": b_ih,
        "lstm.bias_hh_l0": b_hh,
        # Exact aliases matching pufferlib.models.LSTMWrapper
        "cell.weight_ih": w_ih,
        "cell.weight_hh": w_hh,
        "cell.bias_ih": b_ih,
        "cell.bias_hh": b_hh,
        # Non-contiguous transposed view + empty tensor edge case
        "non_contig": torch.randn(8, 12).t(),
        "empty_buf": torch.empty(0, dtype=torch.float32),
    }


def _make_tied_prenorm_state_dict(num_pairs: int = 10) -> dict[str, torch.Tensor]:
    """Build a real-shape SMART-style state dict with 2*num_pairs tied LayerNorm weight/bias aliases."""
    torch.manual_seed(29)
    sd: dict[str, torch.Tensor] = {}
    for idx in range(num_pairs):
        w = torch.randn(64, dtype=torch.float32)
        b = torch.randn(64, dtype=torch.float32)
        sd[f"encoder.layers.{idx}.attn_prenorm_x_src.weight"] = w
        sd[f"encoder.layers.{idx}.attn_prenorm_x_src.bias"] = b
        sd[f"encoder.layers.{idx}.attn_prenorm_x_dst.weight"] = w
        sd[f"encoder.layers.{idx}.attn_prenorm_x_dst.bias"] = b
    return sd


def test_safetensors_shared_aliases_lstm_flat_storage_and_tied_prenorms(tmp_path: Path):
    """Verify dedup of exact aliases into __metadata__['shared_aliases'] + flat-storage slice cloning."""
    # 1. Shared-storage cuDNN LSTM views + 4 exact aliases
    lstm_sd = _make_flat_storage_lstm_state_dict()
    with pytest.raises(RuntimeError):
        raw_save_file(
            {k: v.contiguous() for k, v in lstm_sd.items()},
            str(tmp_path / "naive_lstm.safetensors"),
        )

    lstm_path = tmp_path / "lstm.safetensors"
    info = save_safetensors_shared(
        lstm_sd,
        lstm_path,
        metadata={"epoch": 7, "tag": "unit", "config": {"hidden_size": 256}},
    )
    assert info["exact_aliases"] == 4
    assert info["cloned_views"] >= 4  # 3 disjoint flat-storage slices + 1 non-contiguous view

    with safe_open(str(lstm_path), framework="pt", device="cpu") as f:
        raw_meta = f.metadata() or {}
    assert raw_meta[FORMAT_KEY] == FORMAT_PT
    aliases = json.loads(raw_meta[SHARED_ALIASES_KEY])
    assert aliases == {
        "cell.bias_hh": "lstm.bias_hh_l0",
        "cell.bias_ih": "lstm.bias_ih_l0",
        "cell.weight_hh": "lstm.weight_hh_l0",
        "cell.weight_ih": "lstm.weight_ih_l0",
    }

    for backend in ("mmap", "pread"):
        loaded = load_safetensors_shared(lstm_path, device="cpu", backend=backend)
        assert set(loaded.keys()) == set(lstm_sd.keys())
        for k, ref in lstm_sd.items():
            assert torch.equal(loaded[k], ref), f"Bit-exact mismatch on {k} ({backend})"
        for alias_k, canon_k in aliases.items():
            assert loaded[alias_k].data_ptr() == loaded[canon_k].data_ptr()
            assert loaded[alias_k] is loaded[canon_k]

    peeked = peek_checkpoint_metadata(lstm_path)
    assert peeked["format"] == "pt"
    assert peeked["epoch"] == 7
    assert peeked["tag"] == "unit"
    assert peeked["config"] == {"hidden_size": 256}

    # 2. 20 tied attn_prenorm_x_dst/src pairs (matching SMART_epoch_030)
    prenorm_sd = _make_tied_prenorm_state_dict(num_pairs=10)
    with pytest.raises(RuntimeError):
        raw_save_file(prenorm_sd, str(tmp_path / "naive_prenorm.safetensors"))

    prenorm_path = tmp_path / "prenorm.safetensors"
    pinfo = save_safetensors_shared(prenorm_sd, prenorm_path)
    assert pinfo["exact_aliases"] == 20
    assert pinfo["saved_tensors"] == 20

    loaded_pre, raw_pre_meta = load_safetensors_shared(prenorm_path, device="cpu", return_metadata=True)
    assert raw_pre_meta[FORMAT_KEY] == FORMAT_PT
    pre_aliases = json.loads(raw_pre_meta[SHARED_ALIASES_KEY])
    assert len(pre_aliases) == 20
    assert set(loaded_pre.keys()) == set(prenorm_sd.keys())
    for k, ref in prenorm_sd.items():
        assert torch.equal(loaded_pre[k], ref)
    for alias_k, canon_k in pre_aliases.items():
        assert loaded_pre[alias_k].data_ptr() == loaded_pre[canon_k].data_ptr()


@pytest.mark.parametrize(
    ("rel_path", "expected_aliases", "is_smart_ckpt"),
    [
        ("weights/simple_ppo.pt", 4, False),
        ("weights/conditioned_ppo.pt", 4, False),
        ("weights/SMART_epoch_030.pt", 20, True),
    ],
)
def test_real_repo_weights_safetensors_roundtrip_bitexact(
    tmp_path: Path,
    rel_path: str,
    expected_aliases: int,
    is_smart_ckpt: bool,
):
    """Verify exact 0.0 (torch.equal=True) round-trip & alias preservation on all 3 real weights."""
    src_path = REPO_ROOT / rel_path
    if not src_path.is_file():
        pytest.skip(f"Missing real checkpoint {src_path}")

    obj = torch.load(str(src_path), map_location="cpu", weights_only=False)
    if is_smart_ckpt:
        ref_sd = obj["model_state_dict"]
        extra_meta = {
            "epoch": int(obj["epoch"]),
            "global_step": int(obj["global_step"]),
            "wandb_run_id": str(obj["wandb_run_id"]),
            "config": obj["config"],
        }
    else:
        ref_sd = obj
        extra_meta = {"source": rel_path}

    # Naive save_file must fail on all 3 real weights due to shared memory
    with pytest.raises(RuntimeError):
        raw_save_file(ref_sd, str(tmp_path / "naive_fail.safetensors"))

    st_path = tmp_path / (src_path.stem + ".safetensors")
    save_info = save_safetensors_shared(ref_sd, st_path, metadata=extra_meta)
    assert save_info["exact_aliases"] == expected_aliases

    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        header_meta = f.metadata() or {}
    assert header_meta[FORMAT_KEY] == FORMAT_PT
    aliases = json.loads(header_meta[SHARED_ALIASES_KEY])
    assert len(aliases) == expected_aliases

    for backend in ("mmap", "pread"):
        loaded = load_safetensors_shared(st_path, device="cpu", backend=backend)
        assert set(loaded.keys()) == set(ref_sd.keys())
        for k, ref_t in ref_sd.items():
            assert torch.equal(loaded[k], ref_t), f"Mismatch on {rel_path}:{k} ({backend})"
        for alias_k, canon_k in aliases.items():
            assert loaded[alias_k].data_ptr() == loaded[canon_k].data_ptr()

    # Verify legacy .pt fallback vs .safetensors through unified loader
    sd_from_pt = load_weights_state_dict(src_path, device="cpu")
    sd_from_st = load_weights_state_dict(st_path, device="cpu")
    assert set(sd_from_pt.keys()) == set(sd_from_st.keys())
    for k in sd_from_pt:
        assert torch.equal(sd_from_pt[k], sd_from_st[k])

    if is_smart_ckpt:
        peeked = peek_checkpoint_metadata(st_path)
        assert peeked["epoch"] == obj["epoch"]
        assert peeked["global_step"] == obj["global_step"]
        assert peeked["wandb_run_id"] == obj["wandb_run_id"]
        assert peeked["config"] == obj["config"]

        # Verify planning/smart.py loader produces bit-exact PredictionModel from .pt vs .safetensors
        from pufferlib.planning.smart import _load_smart_model_from_path

        m_pt = _load_smart_model_from_path(str(src_path), torch.device("cpu"))
        m_st = _load_smart_model_from_path(str(st_path), torch.device("cpu"))
        pt_params = m_pt.state_dict()
        st_params = m_st.state_dict()
        assert set(pt_params.keys()) == set(st_params.keys())
        for k in pt_params:
            assert torch.equal(pt_params[k], st_params[k]), f"SMART model param mismatch on {k}"
        # Parameter tying on loaded model remains intact
        assert (
            m_st.encoder.map_encoder.pt2pt_layers[0].attn_prenorm_x_dst.weight.data_ptr()
            == m_st.encoder.map_encoder.pt2pt_layers[0].attn_prenorm_x_src.weight.data_ptr()
        )


def test_puffer_prediction_and_prefix_stripping_roundtrip(tmp_path: Path):
    """Verify PufferPrediction save/load split (.safetensors + .state.pt), legacy .pt fallback, & prefix stripping."""
    from pufferlib.prediction.puffer_prediction import PufferPrediction

    class _TiedTinyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(8, 8)
            self.norm_src = nn.LayerNorm(8)
            self.norm_dst = self.norm_src

    torch.manual_seed(42)
    model_a = _TiedTinyModel()
    cfg = {
        "train": {
            "learning_rate": "1e-3",
            "weight_decay": "0.01",
            "warmup_epochs": "1",
            "max_epochs": "5",
            "checkpoint_dir": str(tmp_path / "ckpts"),
        }
    }
    fake_run = type("_Run", (), {"id": "run_xyz", "name": "run_xyz"})()
    trainer_a = PufferPrediction(cfg, model_a, train_loader=[], val_loader=[], device="cpu", wandb_run=fake_run)
    trainer_a.epoch = 3
    trainer_a.global_step = 420
    # Step optimizer once so optimizer state is non-empty
    loss = model_a.norm_dst(model_a.lin(torch.randn(4, 8))).sum()
    loss.backward()
    trainer_a.optimizer.step()
    trainer_a.scheduler.step()

    saved_path = Path(trainer_a.save_checkpoint())
    assert saved_path.suffix == ".safetensors"
    assert saved_path.is_file()
    assert companion_state_path(saved_path).is_file()

    # Header-only peek reads epoch / global_step / wandb_run_id / config cleanly
    meta = peek_checkpoint_metadata(saved_path)
    assert meta["format"] == "pt"
    assert meta["epoch"] == 3
    assert meta["global_step"] == 420
    assert meta["wandb_run_id"] == "run_xyz"
    assert meta["trackio_run_id"] == "run_xyz"
    assert meta["config"]["train"]["learning_rate"] == "1e-3"

    # Load into fresh trainer from .safetensors + sidecar
    model_b = _TiedTinyModel()
    trainer_b = PufferPrediction(cfg, model_b, train_loader=[], val_loader=[], device="cpu")
    loaded_ckpt = trainer_b.load_checkpoint(str(saved_path))
    assert trainer_b.epoch == 3
    assert trainer_b.global_step == 420
    assert loaded_ckpt["wandb_run_id"] == "run_xyz"
    for k, ref_t in model_a.state_dict().items():
        assert torch.equal(model_b.state_dict()[k], ref_t)
    assert model_b.norm_dst.weight.data_ptr() == model_b.norm_src.weight.data_ptr()

    # Legacy .pt save + load fallback produces identical weights
    legacy_pt = tmp_path / "legacy_epoch_003.pt"
    trainer_a.save_checkpoint(str(legacy_pt))
    model_c = _TiedTinyModel()
    trainer_c = PufferPrediction(cfg, model_c, train_loader=[], val_loader=[], device="cpu")
    trainer_c.load_checkpoint(str(legacy_pt))
    assert trainer_c.epoch == 3
    assert trainer_c.global_step == 420
    for k, ref_t in model_a.state_dict().items():
        assert torch.equal(model_c.state_dict()[k], ref_t)

    # Prefix stripping on _orig_mod. & module. wrappers
    wrapped_sd = {f"module._orig_mod.{k}": v for k, v in model_a.state_dict().items()}
    st_wrapped = tmp_path / "wrapped.safetensors"
    save_safetensors_shared(wrapped_sd, st_wrapped)
    loaded_clean = load_weights_state_dict(st_wrapped, device="cpu")
    assert set(loaded_clean.keys()) == set(model_a.state_dict().keys())
    for k, ref_t in model_a.state_dict().items():
        assert torch.equal(loaded_clean[k], ref_t)

    # load_smart_checkpoint works on both .safetensors and legacy .pt
    sd_st, meta_st = load_smart_checkpoint(saved_path, device="cpu")
    sd_pt, meta_pt = load_smart_checkpoint(legacy_pt, device="cpu")
    assert meta_st["epoch"] == meta_pt["epoch"] == 3
    for k in sd_pt:
        assert torch.equal(sd_st[k], sd_pt[k])


def test_pufferl_save_checkpoint_writes_safetensors_with_shared_aliases(tmp_path: Path):
    """Verify PuffeRL.save_checkpoint writes .safetensors (with LSTM shared_aliases) + trainer_state.pt."""
    import gymnasium

    from pufferlib.models import LSTMWrapper
    from pufferlib.ocean.torch import Drive as DrivePolicy
    from pufferlib.pufferl import NoLogger, PuffeRL

    class _SpaceEnv:
        single_observation_space = gymnasium.spaces.Box(-np.inf, np.inf, shape=(1151,), dtype=np.float32)
        single_action_space = gymnasium.spaces.MultiDiscrete([91])
        max_partner_objects = 31
        partner_features = 8
        max_road_objects = 128
        road_features = 7
        dynamics_model = "classic"

    torch.manual_seed(7)
    space_env = _SpaceEnv()
    policy = LSTMWrapper(space_env, DrivePolicy(space_env, input_size=64, hidden_size=256), 256, 256)
    opt = torch.optim.Adam(policy.parameters(), lr=1e-4)

    # Lightweight PuffeRL instance exercising real save_checkpoint() directly
    stub = object.__new__(PuffeRL)
    stub.logger = NoLogger({"tag": "unit_ckpt"})
    stub.config = {"data_dir": str(tmp_path), "env": "puffer_drive"}
    stub.epoch = 5
    stub.global_step = 1024
    stub.uncompiled_policy = policy
    stub.optimizer = opt

    saved = Path(stub.save_checkpoint())
    assert saved.suffix == ".safetensors"
    assert saved.is_file()
    state_pt = saved.parent / "trainer_state.pt"
    assert state_pt.is_file()

    with safe_open(str(saved), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
    assert meta[FORMAT_KEY] == FORMAT_PT
    aliases = json.loads(meta[SHARED_ALIASES_KEY])
    assert len(aliases) == 4

    loaded_sd = load_weights_state_dict(saved, device="cpu", weights_only=True)
    for k, ref_t in policy.state_dict().items():
        assert torch.equal(loaded_sd[k], ref_t)
    for alias_k, canon_k in aliases.items():
        assert loaded_sd[alias_k].data_ptr() == loaded_sd[canon_k].data_ptr()

    # Legacy .pt fallback via same load_weights_state_dict produces exact 0.0 parity
    legacy_pt = tmp_path / "legacy_policy.pt"
    torch.save(policy.state_dict(), legacy_pt)
    loaded_legacy = load_weights_state_dict(legacy_pt, device="cpu", weights_only=True)
    for k, ref_t in policy.state_dict().items():
        assert torch.equal(loaded_legacy[k], ref_t)


def test_trackio_dir_post_import_sync_across_all_cached_modules(tmp_path: Path):
    """Verify sync_trackio_dir / TrackioLogger isolate TRACKIO_DIR even after trackio is imported."""
    dir_a = (tmp_path / "dir_a").resolve()
    dir_b = (tmp_path / "dir_b").resolve()
    dir_a.mkdir(parents=True)
    dir_b.mkdir(parents=True)

    script = f"""
import os, sys
from pathlib import Path

dir_a = Path({str(dir_a)!r}).resolve()
dir_b = Path({str(dir_b)!r}).resolve()

os.environ["TRACKIO_DIR"] = str(dir_a)
os.environ.pop("TRACKIO_LOGBOOK_AUTONOTE", None)

# Import trackio AND all 5 TRACKIO_DIR-caching modules BEFORE changing directory
import trackio
import trackio.utils
import trackio.sqlite_storage
import trackio.bucket_storage
import trackio.registry_bucket
import trackio.media.media
import trackio.run
import trackio.table

from pufferlib.pufferl import TrackioLogger

logger = TrackioLogger({{
    "trackio_project": "bbx-sync-test",
    "trackio_name": "post-import-run",
    "trackio_dir": str(dir_b),
}})
assert os.environ["TRACKIO_DIR"] == str(dir_b)
assert os.environ["TRACKIO_LOGBOOK_AUTONOTE"] == "0"
for mod_name in (
    "trackio",
    "trackio.utils",
    "trackio.sqlite_storage",
    "trackio.bucket_storage",
    "trackio.registry_bucket",
):
    mod = sys.modules[mod_name]
    assert Path(mod.TRACKIO_DIR) == dir_b, f"{{mod_name}}.TRACKIO_DIR={{mod.TRACKIO_DIR}} != {{dir_b}}"
for mod_name in ("trackio.utils", "trackio.media.media", "trackio.run", "trackio.table"):
    mod = sys.modules[mod_name]
    assert Path(mod.MEDIA_DIR) == dir_b / "media", f"{{mod_name}}.MEDIA_DIR={{mod.MEDIA_DIR}}"

logger.log({{"loss": 0.25, "reward": 1.5}}, step=1)
logger.close(None)

# Env & cached module dirs restored cleanly back to dir_a after close()
assert os.environ["TRACKIO_DIR"] == str(dir_a)
assert Path(sys.modules["trackio.sqlite_storage"].TRACKIO_DIR) == dir_a
"""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    subprocess.run([sys.executable, "-c", script], env=env, check=True)

    assert list(dir_a.glob("*.db")) == [], f"Leaked SQLite DB into stale dir_a: {list(dir_a.glob('*.db'))}"
    dbs_b = list(dir_b.glob("*.db"))
    assert len(dbs_b) >= 1, f"Expected Trackio SQLite DB in synced dir_b ({dir_b})"


def test_trackio_hardening_flags_remote_blocking_and_batched_logging(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify auto_log_*=False, embed=False, TRACKIO_LOGBOOK_AUTONOTE=0, no space_id/bucket_id, and batched log."""
    from pufferlib.pufferl import TrackioLogger

    monkeypatch.delenv("TRACKIO_SPACE_ID", raising=False)
    monkeypatch.delenv("TRACKIO_BUCKET_ID", raising=False)
    monkeypatch.delenv("TRACKIO_SERVER_URL", raising=False)

    # 1. Remote uploads must be rejected
    with pytest.raises(ValueError, match="space_id"):
        validate_local_only_trackio(space_id="user/public-space")
    with pytest.raises(ValueError, match="bucket_id"):
        validate_local_only_trackio(bucket_id="user/public-bucket")
    with pytest.raises(ValueError, match="webhook_url"):
        validate_local_only_trackio(webhook_url="https://hooks.example.com/abc")
    with pytest.raises(ValueError, match="server_url"):
        validate_local_only_trackio(server_url="https://remote.example.com")
    # Loopback server URL is allowed
    validate_local_only_trackio(server_url="http://127.0.0.1:7860")

    # TrackioLogger rejects trackio_space_id and trackio_bucket_id
    with pytest.raises(ValueError, match="space_id"):
        TrackioLogger({"trackio_project": "p", "trackio_dir": str(tmp_path / "tr"), "trackio_space_id": "u/s"})
    with pytest.raises(ValueError, match="bucket_id"):
        TrackioLogger({"trackio_project": "p", "trackio_dir": str(tmp_path / "tr"), "trackio_bucket_id": "u/b"})

    monkeypatch.setenv("TRACKIO_SPACE_ID", "env/public-space")
    with pytest.raises(ValueError, match="space_id"):
        init_trackio_local(project="p", trackio_dir=tmp_path / "tr")
    monkeypatch.delenv("TRACKIO_SPACE_ID", raising=False)

    # 2. Verify exact kwargs passed to trackio.init and batched dict passed to trackio.log
    captured_init: list[dict] = []
    captured_logs: list[tuple[dict, int]] = []
    finished: list[bool] = []

    class _FakeTrackio:
        class Video:
            pass

        class Image:
            pass

        @staticmethod
        def init(**kwargs):
            captured_init.append(kwargs)
            return type("_Run", (), {"name": "fake-run"})()

        @staticmethod
        def log(payload, step=None):
            captured_logs.append((dict(payload), int(step)))

        @staticmethod
        def finish():
            finished.append(True)

    monkeypatch.setitem(sys.modules, "trackio", _FakeTrackio)
    tr_dir = tmp_path / "isolated_tr"
    logger = TrackioLogger({"trackio_project": "bbx-unit", "trackio_dir": str(tr_dir), "tag": "t1"})
    try:
        assert os.environ["TRACKIO_LOGBOOK_AUTONOTE"] == "0"
        assert os.environ["TRACKIO_DIR"] == str(tr_dir.resolve())
        assert len(captured_init) == 1
        kw = captured_init[0]
        assert kw["auto_log_gpu"] is False
        assert kw["auto_log_cpu"] is False
        assert kw["embed"] is False
        assert "space_id" not in kw
        assert "bucket_id" not in kw
        assert "webhook_url" not in kw

        # Batched per-step dict logging: single trackio.log call for all metrics
        logger.log({"loss": 1.2, "entropy": 0.4, "sps": 5000}, step=10)
        assert len(captured_logs) == 1
        assert captured_logs[0] == ({"loss": 1.2, "entropy": 0.4, "sps": 5000.0}, 10)
    finally:
        logger.close(None)
    assert finished == [True]


def test_temp_video_cleanup_gif_and_mp4(tmp_path: Path):
    """Verify temporary GIF/MP4 files are unlinked after Trackio ingestion, GC, or error."""
    from PIL import Image

    # 1. Auto-cleanup Trackio video unlinks temp GIF immediately after trackio.log ingestion
    tr_dir = (tmp_path / "video_tr").resolve()
    gif_logged = tmp_path / "ep_logged.gif"
    gif_dropped = tmp_path / "ep_dropped.gif"
    frames = [Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)) for _ in range(2)]
    for path in (gif_logged, gif_dropped):
        frames[0].save(str(path), save_all=True, append_images=frames[1:], duration=100, loop=0)
        assert path.exists()

    script = f"""
import gc
from pathlib import Path
from pufferlib.pufferl import TrackioLogger
from pufferlib.tracking import make_autocleanup_trackio_video

tr_dir = Path({str(tr_dir)!r})
gif_logged = Path({str(gif_logged)!r})
gif_dropped = Path({str(gif_dropped)!r})

logger = TrackioLogger({{"trackio_project": "bbx-vid", "trackio_name": "vid-clean", "trackio_dir": str(tr_dir)}})
try:
    vid_logged = make_autocleanup_trackio_video(gif_logged, format="gif")
    assert gif_logged.exists()
    logger.log({{"traffic_mix/episode_0": vid_logged}}, step=1)
    assert not gif_logged.exists(), "Temp GIF leaked after trackio.log()!"

    vid_dropped = make_autocleanup_trackio_video(gif_dropped, format="gif")
    assert gif_dropped.exists()
    del vid_dropped
    gc.collect()
    assert not gif_dropped.exists(), "Temp GIF leaked after GC!"
finally:
    logger.close(None)
"""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    subprocess.run([sys.executable, "-c", script], env=env, check=True)

    assert not gif_logged.exists()
    assert not gif_dropped.exists()
    media_gifs = list((tr_dir / "media").rglob("*.gif"))
    assert len(media_gifs) == 1

    # 2. Verify unlink_quietly cleans up temp MP4 even under exception (pufferl.py:735 pattern)
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False, dir=str(tmp_path)) as f:
        mp4_path = Path(f.name)
        f.write(b"dummy")
    assert mp4_path.exists()
    try:
        raise RuntimeError("simulated log failure")
    except RuntimeError:
        pass
    finally:
        unlink_quietly(mp4_path)
    assert not mp4_path.exists()
    # Second unlink is a safe no-op
    unlink_quietly(mp4_path)


def test_zero_wandb_imports_and_sweep_runner_local_trackio(tmp_path: Path):
    """Verify zero `import wandb` statements across the repo and sweep_runner uses local Trackio."""
    scan_dirs = ("src", "examples", "scripts", "benchmarks")
    offenders: list[str] = []
    for rel_dir in scan_dirs:
        base = REPO_ROOT / rel_dir
        if not base.exists():
            continue
        for py_file in base.rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "wandb" or alias.name.startswith("wandb."):
                            offenders.append(f"{py_file.relative_to(REPO_ROOT)}:{node.lineno}")
                elif isinstance(node, ast.ImportFrom):
                    if node.module and (node.module == "wandb" or node.module.startswith("wandb.")):
                        offenders.append(f"{py_file.relative_to(REPO_ROOT)}:{node.lineno}")
    assert offenders == [], f"Residual wandb imports found: {offenders}"

    # Verify scripts/slurm/sweep_runner.py loads cleanly without wandb and builds --trackio commands
    runner_path = REPO_ROOT / "scripts" / "slurm" / "sweep_runner.py"
    spec = importlib.util.spec_from_file_location("bbx_sweep_runner", runner_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert "wandb" not in sys.modules

    sweep_cfg = tmp_path / "grid.json"
    sweep_cfg.write_text(
        json.dumps({"grid": {"train.learning_rate": [1e-4, 3e-4], "train.seed": [1]}}),
        encoding="utf-8",
    )
    trials = mod._load_sweep_trials(str(sweep_cfg))
    assert len(trials) == 2

    cmd = mod.build_train_command(
        {"train": {"learning_rate": 1e-4, "seed": 7}},
        trackio_project="puffer-drive",
        trackio_group="exp1",
        trackio_dir=str(tmp_path / "tr"),
        manual_args=["--train.seed", "99"],
    )
    assert "--trackio" in cmd
    assert "--wandb" not in cmd
    assert "--train.seed" in cmd
    assert "99" in cmd
    # Manual override blocks sweep param for --train.seed
    assert cmd.count("--train.seed") == 1
    assert "--train.learning-rate" in cmd

    # Also ensure sync_trackio_dir creates chmod-700 local dir
    synced = sync_trackio_dir(tmp_path / "direct_sync")
    assert synced.is_dir()
    assert (synced.stat().st_mode & 0o777) == 0o700
    gc.collect()
