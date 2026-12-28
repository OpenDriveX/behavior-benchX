"""Comprehensive algo_exact equivalence & modernization regression tests for BehaviorBenchX."""

from __future__ import annotations

import importlib.util
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import ClassVar

import gymnasium
import numpy as np
import pytest
import torch

import pufferlib
import pufferlib._C
from pufferlib.ocean.drive import binding


def test_src_layout_and_dropin_imports(tmp_path: Path):
    """Verify drop-in top-level `import pufferlib` loads cleanly (editable src/ or wheel site-packages/), no root/src .so shadowing, and no CWD resources symlink."""
    repo_root = Path(__file__).resolve().parents[1]
    pkg_file = pufferlib.__file__.replace("\\", "/")
    assert "/src/pufferlib/" in pkg_file or "/site-packages/pufferlib/" in pkg_file
    assert pufferlib._C.__file__.endswith(".so")
    assert binding.__file__.endswith(".so")
    assert list(repo_root.glob("*.so")) == []
    assert list((repo_root / "src").rglob("*.so")) == []
    assert not (repo_root / "setup.cfg").exists()
    assert not (repo_root / "MANIFEST.in").exists()
    assert not (repo_root / "resources").is_symlink()
    assert not (repo_root / "config").is_symlink()

    # Importing from an external working directory must never pollute CWD with a resources symlink,
    # and must expose PUFFERLIB_RESOURCES_DIR pointing to the package resources directory.
    ext_cwd = tmp_path / "external_dir"
    ext_cwd.mkdir()
    out = subprocess.check_output(
        [sys.executable, "-c", "import os, pufferlib; print(os.environ.get('PUFFERLIB_RESOURCES_DIR', ''))"],
        cwd=str(ext_cwd),
        text=True,
    ).strip()
    assert not (ext_cwd / "resources").exists()
    assert not (ext_cwd / "resources").is_symlink()
    expected_res = (Path(pufferlib.__file__).resolve().parent / "resources").resolve()
    assert Path(out).resolve() == expected_res


def test_yaml_cloader_available():
    import yaml
    assert hasattr(yaml, "CSafeLoader")


def test_radius_ops_cpu_and_cuda_exact():
    """Verify pure-PyTorch and CUDA 2D FMA radius/radius_graph produce identical edges."""
    from pufferlib.prediction.smart import radius_ops as rops

    rng = torch.Generator().manual_seed(7)
    x = torch.randn(40, 2, generator=rng) * 15.0
    y = torch.randn(65, 2, generator=rng) * 15.0
    bx = torch.cat([torch.zeros(18, dtype=torch.long), torch.ones(22, dtype=torch.long)])
    by = torch.cat([torch.zeros(30, dtype=torch.long), torch.ones(35, dtype=torch.long)])

    e_r_cpu = rops.radius(x, y, r=10.0, batch_x=bx, batch_y=by, max_num_neighbors=12)
    e_rg_cpu = rops.radius_graph(x, r=10.0, batch=bx, loop=False, max_num_neighbors=12)
    assert e_r_cpu.shape[0] == 2 and e_rg_cpu.shape[0] == 2
    assert not (e_rg_cpu[0] == e_rg_cpu[1]).any()

    if torch.cuda.is_available():
        xg, yg, bxg, byg = x.cuda(), y.cuda(), bx.cuda(), by.cuda()
        e_r_cuda = rops.radius(xg, yg, r=10.0, batch_x=bxg, batch_y=byg, max_num_neighbors=12).cpu()
        e_rg_cuda = rops.radius_graph(xg, r=10.0, batch=bxg, loop=False, max_num_neighbors=12).cpu()
        assert torch.equal(e_r_cpu, e_r_cuda)
        assert torch.equal(e_rg_cpu, e_rg_cuda)


def test_wosac_interaction_pruning_exact():
    """Verify bounding-circle pruned compute_distance_to_nearest_object matches full Minkowski."""
    from pufferlib.ocean.benchmark import interaction_features as ifeat

    torch.manual_seed(123)
    N, R, T = 16, 4, 25
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cx = torch.randn(N, R, T, device=device) * 20.0
    cy = torch.randn(N, R, T, device=device) * 20.0
    # Force some near/overlapping pairs
    cx[1] = cx[0] + 1.2
    cy[1] = cy[0] + 0.3
    length = torch.full((N, R), 4.8, device=device)
    width = torch.full((N, R), 2.0, device=device)
    heading = torch.rand(N, R, T, device=device) * 6.283185
    valid = torch.ones(N, R, T, dtype=torch.bool, device=device)
    valid[3, :, 10:] = False
    eval_mask = torch.zeros(N, dtype=torch.bool, device=device)
    eval_mask[:10] = True

    ref = ifeat.compute_signed_distances(cx, cy, length, width, heading, valid, eval_mask).min(dim=1).values
    fast = ifeat.compute_distance_to_nearest_object(cx, cy, length, width, heading, valid, eval_mask)
    assert torch.allclose(fast, ref, atol=1e-5, rtol=1e-5)


def test_wosac_map_flat_segments_exact():
    """Verify flat valid segment road-edge signed distance matches padded reference."""
    from pufferlib.ocean.benchmark import map_metric_features as mmf

    torch.manual_seed(456)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Mix of open polylines of varying lengths + one cyclic polyline
    p1 = torch.tensor([[0.0, 0.0], [10.0, 0.0], [20.0, 2.0], [30.0, 2.0]], device=device)
    p2 = torch.tensor([[0.0, -8.0], [15.0, -8.0], [30.0, -8.0]], device=device)
    p3 = torch.tensor([[5.0, 5.0], [9.0, 5.0], [9.0, 9.0], [5.0, 5.0]], device=device)
    px = torch.cat([p1[:, 0], p2[:, 0], p3[:, 0]])
    py = torch.cat([p1[:, 1], p2[:, 1], p3[:, 1]])
    lengths = torch.tensor([len(p1), len(p2), len(p3)], dtype=torch.long, device=device)

    A, T = 8, 20
    cx = torch.rand(A, T, device=device) * 30.0
    cy = torch.rand(A, T, device=device) * 20.0 - 10.0
    length = torch.full((A,), 4.5, device=device)
    width = torch.full((A,), 2.0, device=device)
    heading = torch.rand(A, T, device=device) * 6.283185
    valid = torch.ones(A, T, dtype=torch.bool, device=device)
    valid[2, 15:] = False

    # Reference padded implementation
    boxes = torch.stack([cx, cy, length[:, None].expand(A, T), width[:, None].expand(A, T), heading], dim=-1)
    corners = mmf.get_2d_box_corners(boxes.reshape(-1, 5)).reshape(-1, 2)
    padded, pvalid = mmf._pad_polylines(px, py, lengths)
    ref_corners = mmf._compute_signed_distance_to_polylines(corners, padded, pvalid).reshape(A, T, 4).max(dim=-1).values
    ref = torch.where(valid, ref_corners, ref_corners.new_full((), -mmf.EXTREMELY_LARGE_DISTANCE))

    fast = mmf.compute_distance_to_road_edge(cx, cy, length, width, heading, valid, px, py, lengths)
    assert torch.allclose(fast, ref, atol=1e-5, rtol=1e-5)


def test_wosac_vectorized_histogram_exact_with_nans():
    """Verify vectorized histogram_estimate matches np.histogram exactly including NaNs and boundary values."""
    from pufferlib.ocean.benchmark.estimators import histogram_estimate

    rng = np.random.default_rng(99)
    n_agents, sample_size = 24, 300
    min_val, max_val, num_bins, smooth = -5.0, 25.0, 50, 0.1
    sim = rng.uniform(-7.0, 28.0, size=(n_agents, sample_size))
    sim[:, 0] = np.nan
    sim[:, 1] = min_val
    sim[:, 2] = max_val
    log = rng.uniform(-6.0, 26.0, size=(n_agents, 40))
    log[:, 0] = min_val
    log[:, 1] = max_val

    fast = histogram_estimate(log, sim, min_val, max_val, num_bins, smooth)

    # Reference using np.histogram + np.digitize
    edges = np.linspace(min_val, max_val, num_bins + 1)
    sim_c = np.clip(sim, min_val, max_val)
    log_c = np.clip(log, min_val, max_val)
    counts = np.array([np.histogram(sim_c[i], bins=edges)[0] for i in range(n_agents)], dtype=float) + smooth
    probs = counts / counts.sum(axis=1, keepdims=True)
    bins = np.clip(np.digitize(log_c, edges, right=False) - 1, 0, num_bins - 1)
    ref = np.log(probs[np.arange(n_agents)[:, None], bins])
    assert np.allclose(fast, ref, atol=1e-12, rtol=1e-12)


def test_ppo_split_road_encoder_and_lstm_reset_parity():
    """Verify split-weight road encoder and batched cuDNN LSTM spans match step-by-step reference."""
    import torch.nn.functional as F

    from pufferlib.models import LSTMWrapper
    from pufferlib.ocean.torch import Drive as DrivePolicy

    class _SpaceEnv:
        single_observation_space = gymnasium.spaces.Box(-np.inf, np.inf, shape=(1151,), dtype=np.float32)
        single_action_space = gymnasium.spaces.MultiDiscrete([91])
        max_partner_objects = 31
        partner_features = 8
        max_road_objects = 128
        road_features = 7
        dynamics_model = "classic"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(11)
    inner = DrivePolicy(_SpaceEnv(), input_size=64, hidden_size=128).to(device)
    policy = LSTMWrapper(_SpaceEnv(), inner, input_size=128, hidden_size=128).to(device)

    B, T = 8, 10
    x = torch.randn(B, T, 1151, device=device)
    x[:, :, 255:].view(B, T, 128, 7)[:, :, :, 6] = torch.randint(0, 7, (B, T, 128), device=device).float()

    # 1. Verify split-weight road encoder vs F.one_hot
    obs0 = x[:, 0, :]
    road_obj = obs0[:, 255:].view(B, 128, 7)
    oh = F.one_hot(road_obj[:, :, 6].long(), num_classes=7)
    ref_road = inner.road_encoder(torch.cat([road_obj[:, :, :6], oh], dim=2)).max(dim=1).values
    from pufferlib.ocean.torch import _encode_road_objects
    fast_road = _encode_road_objects(inner.road_encoder, road_obj, 7).max(dim=1).values
    assert torch.allclose(fast_road, ref_road, atol=1e-5, rtol=1e-5)

    # 2. Verify LSTMWrapper mid-sequence reset parity
    h0 = torch.randn(B, 128, device=device)
    c0 = torch.randn(B, 128, device=device)
    resets = torch.zeros(B, T, device=device)
    resets[0, 0] = 1.0
    resets[2, 3] = 1.0
    resets[5, 7] = 1.0
    act = torch.zeros(B, T, 1, device=device)

    h, c = h0.clone(), c0.clone()
    logs_ref, vals_ref = [], []
    for t in range(T):
        m = (resets[:, t] == 1.0).unsqueeze(-1)
        h = torch.where(m, torch.zeros_like(h), h)
        c = torch.where(m, torch.zeros_like(c), c)
        enc = policy.policy.encode_observations(x[:, t, :])
        h, c = policy.cell(enc, (h, c))
        lg, vl = policy.policy.decode_actions(h)
        logs_ref.append(lg[0])
        vals_ref.append(vl.flatten())
    logs_ref = torch.stack(logs_ref, dim=1).reshape(B * T, -1)
    vals_ref = torch.stack(vals_ref, dim=1)

    st = {"lstm_h": h0.clone(), "lstm_c": c0.clone(), "action": act}
    logs_new, vals_new = policy(x, st, resets)
    assert torch.allclose(logs_new[0], logs_ref, atol=1e-3, rtol=1e-3)
    assert torch.allclose(vals_new, vals_ref, atol=1e-3, rtol=1e-3)
    assert torch.allclose(st["lstm_h"], h, atol=1e-3, rtol=1e-3)
    assert torch.allclose(st["lstm_c"], c, atol=1e-3, rtol=1e-3)


def test_video_writer_and_trackio_logger(tmp_path: Path):
    """Verify PyAV MP4 + Pillow GIF writer and TrackioLogger (including list[trackio.Video] expansion) work cleanly."""
    import sqlite3

    from pufferlib.pufferl import TrackioLogger, WandbLogger, _save_video_frames

    assert WandbLogger is TrackioLogger

    frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(4)]
    mp4 = str(tmp_path / "clip.mp4")
    mp4_b = str(tmp_path / "clip_b.mp4")
    gif = str(tmp_path / "clip.gif")
    _save_video_frames(mp4, frames, fps=10)
    _save_video_frames(mp4_b, frames, fps=10)
    _save_video_frames(gif, frames, fps=10)
    assert os.path.getsize(mp4) > 0
    assert os.path.getsize(gif) > 0

    # Run TrackioLogger in a fresh subprocess with TRACKIO_DIR set before `import trackio`
    # so trackio.utils.TRACKIO_DIR is cleanly isolated to tmp_path and never touches ~/.cache/huggingface/trackio.
    trackio_dir = tmp_path / "trackio"
    home_trackio = Path.home() / ".cache" / "huggingface" / "trackio"
    before_home = sorted(str(p) for p in home_trackio.rglob("*")) if home_trackio.exists() else None
    env = os.environ.copy()
    env["TRACKIO_DIR"] = str(trackio_dir)
    env["TRACKIO_LOGBOOK_AUTONOTE"] = "0"
    script = (
        "import warnings, numpy as np, trackio\n"
        "from pufferlib.pufferl import TrackioLogger\n"
        f"mp4, mp4_b = {mp4!r}, {mp4_b!r}\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always')\n"
        "    logger = TrackioLogger({'trackio_project': 'bbx-test', 'tag': 'unit', 'wandb_group': 'test'})\n"
        "    logger.log({\n"
        "        'loss': 0.5,\n"
        "        'video': trackio.Video(mp4, format='mp4', fps=10),\n"
        "        'image': trackio.Image(np.zeros((16, 16, 3), dtype=np.uint8)),\n"
        "        'render/world_state': [trackio.Video(mp4, format='mp4', fps=10)],\n"
        "        'render/agent_view': [\n"
        "            trackio.Video(mp4, format='mp4', fps=10),\n"
        "            trackio.Video(mp4_b, format='mp4', fps=10),\n"
        "        ],\n"
        "    }, step=1)\n"
        "    logger.close(mp4)\n"
        "json_warns = [str(w.message) for w in caught if 'not JSON serializable' in str(w.message)]\n"
        "assert json_warns == [], f'Unexpected Trackio JSON warnings: {json_warns}'\n"
    )
    subprocess.run([sys.executable, "-c", script], env=env, cwd=str(tmp_path), check=True)

    media_mp4s = list((trackio_dir / "media").rglob("*.mp4"))
    assert len(media_mp4s) >= 4, f"Expected >= 4 persisted mp4 media files, got {media_mp4s}"

    dbs = list(trackio_dir.rglob("*.db"))
    assert len(dbs) >= 1, f"Expected Trackio SQLite db in {trackio_dir}"
    con = sqlite3.connect(str(dbs[0]))
    try:
        rows = con.execute("SELECT metrics FROM metrics").fetchall()
    finally:
        con.close()
    decoded = [r[0].decode("utf-8") if isinstance(r[0], bytes) else str(r[0]) for r in rows]
    joined = "\n".join(decoded)
    for expected_key in ("video", "render/world_state", "render/agent_view/0", "render/agent_view/1"):
        assert expected_key in joined, f"Missing logged key {expected_key!r} in Trackio DB metrics"
    after_home = sorted(str(p) for p in home_trackio.rglob("*")) if home_trackio.exists() else None
    assert after_home == before_home, f"TrackioLogger leaked files into {home_trackio}: {after_home}"


def test_tfrecord_reader_and_nuplan_integration_imports():
    """Verify pure-Python TFRecord/Waymo reader and nuplan_integration modules import cleanly."""
    repo_root = Path(__file__).resolve().parents[1]
    tfr_path = repo_root / "data_utils" / "womd" / "tfrecord_reader.py"
    spec = importlib.util.spec_from_file_location("tfrecord_reader", tfr_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    assert hasattr(mod, "iter_tfrecord")

    pytest.importorskip("nuplan")
    for mod_name in (
        "nuplan._fast._fast_sim_cpp",
        "pufferlib.nuplan_integration.observation_builder",
        "pufferlib.nuplan_integration.planner",
        "pufferlib.nuplan_integration.pdm_planner",
        "pufferlib.nuplan_integration.pdm_ppo_planner",
        "pufferlib.nuplan_integration.smart_planner",
        "pufferlib.nuplan_integration.nuplan_to_binary",
    ):
        assert importlib.import_module(mod_name) is not None


def test_compute_puff_advantage_cpu_and_cuda():
    """Verify C++/CUDA compute_puff_advantage runs cleanly on both CPU and CUDA."""
    for dev in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        B, H = 8, 16
        vals = torch.randn(B, H + 1, device=dev)
        rews = torch.randn(B, H + 1, device=dev)
        terms = torch.zeros(B, H + 1, device=dev)
        truncs = torch.zeros(B, H, device=dev)
        imp = torch.ones(B, H, device=dev)
        adv = torch.zeros(B, H, device=dev)
        torch.ops.pufferlib.compute_puff_advantage(vals, rews, terms, truncs, imp, adv, 0.98, 0.95, 1.0, 1.0)
        assert torch.isfinite(adv).all()
        assert adv.abs().sum().item() > 0.0


def _write_synthetic_pdm_map(bin_path: Path) -> None:
    """Create a self-contained multi-lane synthetic binary map for PDM regression tests."""
    from pufferlib.ocean.drive.drive import save_map_binary

    T = 91
    dt = 0.1

    def _make_vehicle(vid: int, x0: float, y0: float, vx: float, gx: float, gy: float) -> dict:
        return {
            "id": vid,
            "type": "vehicle",
            "position": [{"x": x0 + vx * dt * t, "y": y0, "z": 0.0} for t in range(T)],
            "velocity": [{"x": vx, "y": 0.0, "z": 0.0} for _ in range(T)],
            "heading": [0.0 for _ in range(T)],
            "valid": [1 for _ in range(T)],
            "width": 2.0,
            "length": 4.8,
            "height": 1.6,
            "goalPosition": {"x": gx, "y": gy, "z": 0.0},
            "mark_as_expert": False,
        }

    lane0_geom = [{"x": float(x), "y": 0.0, "z": 0.0} for x in range(0, 105, 5)]
    lane1_geom = [{"x": float(x), "y": 0.0, "z": 0.0} for x in range(100, 225, 5)]
    lane2_geom = [{"x": float(x), "y": 3.5, "z": 0.0} for x in range(0, 225, 5)]
    edge_r = [{"x": float(x), "y": -4.0, "z": 0.0} for x in range(0, 225, 10)]
    edge_l = [{"x": float(x), "y": 7.5, "z": 0.0} for x in range(0, 225, 10)]

    map_data = {
        "metadata": {"sdc_track_index": 0, "tracks_to_predict": [{"track_index": 0}]},
        "objects": [
            _make_vehicle(1, 10.0, 0.0, 7.0, 180.0, 0.0),
            _make_vehicle(2, 30.0, 0.0, 3.5, 180.0, 0.0),
            _make_vehicle(3, 45.0, 3.5, 6.0, 180.0, 3.5),
        ],
        "roads": [
            {"id": 100, "type": "lane", "geometry": lane0_geom, "exit_lanes": [101]},
            {"id": 101, "type": "lane", "geometry": lane1_geom, "exit_lanes": []},
            {"id": 102, "type": "lane", "geometry": lane2_geom, "exit_lanes": []},
            {"id": 200, "type": "road_edge", "geometry": edge_r, "exit_lanes": []},
            {"id": 201, "type": "road_edge", "geometry": edge_l, "exit_lanes": []},
        ],
    }
    save_map_binary(map_data, str(bin_path), unique_map_id=0, trajectory_length=T)


def test_pdm_vec_rollout_serial_and_openmp_determinism(tmp_path: Path):
    """[Blocker-1] Verify vec_rollout_pdm matches isolated step-by-step rollouts for gb=1 and gb=2 (OMP=1 and OMP=8)."""
    from pufferlib.ocean.drive.batch_env import DriveBatch
    from pufferlib.ocean.drive.drive import Drive

    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True, exist_ok=True)
    _write_synthetic_pdm_map(split_dir / "map_000000.bin")

    velocities = np.array(
        [f * (100.0 / 3.6) for f in (0.2, 0.4, 0.6, 0.8, 1.0) for _ in (-1.0, 0.0, 1.0)],
        dtype=np.float32,
    )
    offsets = np.array(
        [o for _ in (0.2, 0.4, 0.6, 0.8, 1.0) for o in (-1.0, 0.0, 1.0)],
        dtype=np.float32,
    )
    N = len(velocities)
    H = 40
    target_speed_norm = (80.0 / 3.6) / 100.0

    for gb in (1, 2):
        env = Drive(
            num_agents=3,
            num_maps=1,
            data_root=str(tmp_path),
            split="testing",
            action_type="continuous",
            dynamics_model="classic",
            control_mode="control_vehicles",
            goal_behavior=gb,
            episode_length=91,
            init_steps=0,
        )
        env.reset(seed=42)
        binding.vec_set_movement_mode(env.c_envs, [0], 1)
        binding.vec_set_idm_params(env.c_envs, 1.0, 1.5, 1.0, 2.0)

        batch_env = DriveBatch.from_env(env, N, ego_agent_idx=0)
        batch_ref = DriveBatch.from_env(env, N, ego_agent_idx=0)
        binding.vec_set_idm_params(batch_env.c_envs, 1.0, 1.5, 1.0, 2.0)
        binding.vec_set_idm_params(batch_ref.c_envs, 1.0, 1.5, 1.0, 2.0)

        try:
            for step_i in range(2):
                snapshot = env.create_snapshot()
                snap = snapshot[0]
                try:
                    # 1. Joint vec_rollout_pdm
                    coll = np.zeros(N, dtype=np.float32)
                    offr = np.zeros(N, dtype=np.float32)
                    jerk = np.zeros(N, dtype=np.float32)
                    spd = np.zeros(N, dtype=np.float32)
                    ldist = np.zeros(N, dtype=np.float32)
                    init_gd = np.zeros(N, dtype=np.float32)
                    final_gd = np.zeros(N, dtype=np.float32)
                    trajs = np.zeros((N, H + 1, 2), dtype=np.float32)
                    binding.vec_rollout_pdm(
                        batch_env.c_envs, snap, 0, velocities, offsets, 0, H, float(target_speed_norm), 1,
                        coll, offr, jerk, spd, ldist, init_gd, final_gd, trajs,
                    )

                    # 2. Step-by-step reference on an independent DriveBatch
                    batch_ref.restore_snapshot_broadcast(snap)
                    binding.vec_set_idm_proposals(batch_ref.c_envs, 0, velocities, offsets)
                    ref_coll = np.zeros(N, dtype=np.float32)
                    ref_offr = np.zeros(N, dtype=np.float32)
                    ref_jerk = np.zeros(N, dtype=np.float32)
                    ref_spd = np.zeros(N, dtype=np.float32)
                    ref_ldist = np.zeros(N, dtype=np.float32)
                    ref_final_gd = np.zeros(N, dtype=np.float32)
                    done = np.zeros(N, dtype=np.bool_)
                    _, _, _, igd, _, _, _ = batch_ref.get_decomposed_rewards()
                    ref_init_gd = igd[batch_ref.ego_indices].copy()
                    ref_trajs = np.zeros((N, H + 1, 2), dtype=np.float32)
                    ex, ey = batch_ref.get_ego_positions()
                    ref_trajs[:, 0, 0] = ex
                    ref_trajs[:, 0, 1] = ey
                    flat_zero = np.zeros((N * env.num_agents, 2), dtype=np.float32)
                    for t in range(H):
                        obs, _, terms, truncs = batch_ref.step(flat_zero)
                        prev_done = done.copy()
                        done |= terms[batch_ref.ego_indices] | truncs[batch_ref.ego_indices]
                        c_r, o_r, _, g_d, j_r, l_d, _ = batch_ref.get_decomposed_rewards()
                        ref_coll += c_r[batch_ref.ego_indices]
                        ref_offr += o_r[batch_ref.ego_indices]
                        ref_jerk += np.where(prev_done, 0.0, j_r[batch_ref.ego_indices])
                        ref_ldist += np.where(prev_done, 0.0, l_d[batch_ref.ego_indices])
                        spd_norm = obs[batch_ref.ego_indices, 2]
                        ref_spd += np.where(prev_done, 0.0, np.where(spd_norm > target_speed_norm, -1.0, 0.0))
                        ref_final_gd = np.where(~prev_done, g_d[batch_ref.ego_indices], ref_final_gd)
                        ex, ey = batch_ref.get_ego_positions()
                        ref_trajs[:, t + 1, 0] = np.where(done, ref_trajs[:, t, 0], ex)
                        ref_trajs[:, t + 1, 1] = np.where(done, ref_trajs[:, t, 1], ey)

                    assert np.array_equal(coll, ref_coll), f"gb={gb} step={step_i} coll diff"
                    assert np.array_equal(offr, ref_offr), f"gb={gb} step={step_i} offr diff"
                    assert np.array_equal(jerk, ref_jerk), f"gb={gb} step={step_i} jerk diff"
                    assert np.array_equal(spd, ref_spd), f"gb={gb} step={step_i} spd diff"
                    assert np.array_equal(ldist, ref_ldist), f"gb={gb} step={step_i} ldist diff"
                    assert np.array_equal(init_gd, ref_init_gd), f"gb={gb} step={step_i} init_gd diff"
                    assert np.array_equal(final_gd, ref_final_gd), f"gb={gb} step={step_i} final_gd diff"
                    assert np.array_equal(trajs, ref_trajs), f"gb={gb} step={step_i} traj diff"
                    # Confirm proposals actually produce distinct trajectories (non-degenerate test)
                    assert np.max(np.abs(trajs[0] - trajs[-1])) > 1.0
                finally:
                    env.free_snapshot(snapshot)
                env.step(np.zeros((env.num_agents, 2), dtype=np.float32))
        finally:
            batch_ref.close()
            batch_env.close()
            env.close()

    # 3. Subprocess multi-threaded OpenMP stress test: OMP_NUM_THREADS=1 vs OMP_NUM_THREADS=8 x 30 runs
    probe_code = (
        "import numpy as np, sys\n"
        "from pathlib import Path\n"
        "from pufferlib.ocean.drive import binding\n"
        "from pufferlib.ocean.drive.drive import Drive\n"
        "from pufferlib.ocean.drive.batch_env import DriveBatch\n"
        "root = sys.argv[1]\n"
        "vels = np.array([f * (100.0/3.6) for f in (0.2,0.4,0.6,0.8,1.0) for _ in (-1.0,0.0,1.0)], dtype=np.float32)\n"
        "offs = np.array([o for _ in (0.2,0.4,0.6,0.8,1.0) for o in (-1.0,0.0,1.0)], dtype=np.float32)\n"
        "N, H = len(vels), 40\n"
        "env = Drive(num_agents=3, num_maps=1, data_root=root, split='testing', action_type='continuous',\n"
        "            dynamics_model='classic', control_mode='control_vehicles', goal_behavior=2,\n"
        "            episode_length=91, init_steps=0)\n"
        "env.reset(seed=42)\n"
        "binding.vec_set_movement_mode(env.c_envs, [0], 1)\n"
        "binding.vec_set_idm_params(env.c_envs, 1.0, 1.5, 1.0, 2.0)\n"
        "benv = DriveBatch.from_env(env, N, ego_agent_idx=0)\n"
        "binding.vec_set_idm_params(benv.c_envs, 1.0, 1.5, 1.0, 2.0)\n"
        "snapshot = env.create_snapshot()\n"
        "snap = snapshot[0]\n"
        "base_tr = None\n"
        "base_ld = None\n"
        "for r in range(30):\n"
        "    c,o,j,s,ld,ig,fg = [np.zeros(N, dtype=np.float32) for _ in range(7)]\n"
        "    tr = np.zeros((N, H+1, 2), dtype=np.float32)\n"
        "    binding.vec_rollout_pdm(benv.c_envs, snap, 0, vels, offs, 0, H, (80.0/3.6)/100.0, 1, c,o,j,s,ld,ig,fg,tr)\n"
        "    if base_tr is None:\n"
        "        base_tr, base_ld = tr.copy(), ld.copy()\n"
        "    else:\n"
        "        assert np.array_equal(tr, base_tr), f'OMP drift at iter {r}: {np.max(np.abs(tr - base_tr))}'\n"
        "        assert np.array_equal(ld, base_ld), f'OMP ldist drift at iter {r}'\n"
        "np.savez(sys.argv[2], tr=base_tr, ld=base_ld)\n"
        "env.free_snapshot(snapshot); benv.close(); env.close()\n"
    )
    out1 = tmp_path / "omp1.npz"
    out8 = tmp_path / "omp8.npz"
    for threads, out_file in (("1", out1), ("8", out8)):
        sub_env = os.environ.copy()
        sub_env["OMP_NUM_THREADS"] = threads
        res = subprocess.run(
            [sys.executable, "-c", probe_code, str(tmp_path), str(out_file)],
            env=sub_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"OMP={threads} failed: {res.stderr}"
    d1, d8 = np.load(out1), np.load(out8)
    assert np.array_equal(d1["tr"], d8["tr"]), "OMP=1 vs OMP=8 trajectory mismatch"
    assert np.array_equal(d1["ld"], d8["ld"]), "OMP=1 vs OMP=8 lane_distance mismatch"


def test_smart_attention_pack_eval_weights_invalidation():
    """[Major-1] Verify AttentionLayer.pack_eval_weights invalidates on in-place weight/bias edits and replacement."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    from pufferlib.prediction.smart.attention_layer import AttentionLayer

    torch.manual_seed(7)
    layer = AttentionLayer(
        hidden_dim=64, num_heads=4, head_dim=16, dropout=0.0, bipartite=False, has_pos_emb=True
    ).cuda().eval()
    x = torch.randn(12, 64, device="cuda")
    edge_index = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 0]], dtype=torch.long, device="cuda")
    r = torch.randn(edge_index.size(1), 64, device="cuda")
    dst_ptr, src_sorted, perm = torch.ops.pufferlib.build_csr_cuda(edge_index, x.size(0))
    r_sorted = r.index_select(0, perm).contiguous()

    def _check_parity(tag: str) -> None:
        with torch.no_grad():
            ref = layer(x, r, edge_index)
            w = layer.pack_eval_weights()
            fast, _ = torch.ops.pufferlib.smart_attn_layer_eval(
                x, None, None, r_sorted, dst_ptr, src_sorted, w,
                layer.num_heads, layer.head_dim, float(layer.scale), True, True, False,
            )
            diff = (fast - ref).abs().max().item()
            assert diff < 1e-4, f"{tag}: max diff {diff}"

    _check_parity("initial")
    with torch.no_grad():
        layer.to_s.weight.add_(0.75)
    _check_parity("in-place to_s.weight")
    with torch.no_grad():
        layer.to_k_r.weight.add_(-0.5)
        layer.to_v_r.weight.add_(0.4)
        layer.to_g.bias.add_(0.9)
        layer.attn_prenorm_x_dst.bias.add_(-0.3)
    _check_parity("in-place to_k_r/to_v_r/biases")
    layer.to_q.weight = torch.nn.Parameter(torch.randn_like(layer.to_q.weight))
    _check_parity("replaced nn.Parameter to_q.weight")

    # Also verify unversioned .data in-place mutation parity (cache-free fresh packing)
    with torch.no_grad():
        layer.to_q.weight.data.mul_(1.75)
    _check_parity("unversioned .data in-place to_q.weight")

    # Verify PyTorch 2.x _apply(fn, recurse=...) signature & to_empty() compatibility
    layer._apply(lambda t: t, recurse=False)
    packed_after_apply = layer.pack_eval_weights()
    assert isinstance(packed_after_apply, (list, tuple)) and len(packed_after_apply) > 0
    _check_parity("after _apply(recurse=False)")
    layer.to_empty(device="cpu")

    # Verify FourierEmbedding fused eval parity, unversioned .data safety & backward flow
    from pufferlib.prediction.smart.fourier_embedding import FourierEmbedding

    fe = FourierEmbedding(input_dim=4, hidden_dim=64, num_freq_bands=16).cuda().eval()
    c_in = torch.randn(32, 4, device="cuda")

    def _check_fe(tag: str) -> None:
        with torch.no_grad():
            fe.train()
            ref_fe = fe(c_in)
            fe.eval()
            fast_fe = fe(c_in)
            diff_fe = (fast_fe - ref_fe).abs().max().item()
            assert diff_fe < 1e-5, f"FourierEmbedding {tag}: max diff {diff_fe}"

    _check_fe("initial")
    with torch.no_grad():
        fe.mlps[1][0].weight.add_(0.5)
        fe.freqs.weight.add_(-0.2)
    _check_fe("in-place mutation")
    with torch.no_grad():
        fe.mlps[0][0].weight.data.mul_(1.5)
    _check_fe("unversioned .data in-place mutation")
    fe.mlps[2][3].weight = torch.nn.Parameter(torch.randn_like(fe.mlps[2][3].weight))
    _check_fe("replaced nn.Parameter")
    fe._apply(lambda t: t, recurse=False)
    _check_fe("after _apply(recurse=False)")

    # eval() with grad enabled: consecutive backward passes must work and match grads
    fe.eval()
    fe.zero_grad(set_to_none=True)
    fe(c_in).sum().backward()
    grad_freqs_cold = fe.freqs.weight.grad.clone()
    grad_mlp0_cold = fe.mlps[0][0].weight.grad.clone()
    grad_out_cold = fe.to_out[2].weight.grad.clone()
    fe.zero_grad(set_to_none=True)
    fe(c_in).sum().backward()  # Second backward must not fail with graph-already-freed

    # After a no_grad eval forward, grad-enabled eval must still compute exact gradients
    with torch.no_grad():
        fe(c_in)
    fe.zero_grad(set_to_none=True)
    fe(c_in).sum().backward()
    assert fe.freqs.weight.grad is not None and torch.allclose(fe.freqs.weight.grad, grad_freqs_cold, atol=1e-5)
    assert fe.mlps[0][0].weight.grad is not None and torch.allclose(fe.mlps[0][0].weight.grad, grad_mlp0_cold, atol=1e-5)
    assert fe.to_out[2].weight.grad is not None and torch.allclose(fe.to_out[2].weight.grad, grad_out_cold, atol=1e-5)

    fe.to_empty(device="cpu")


def test_smart_cuda_ops_empty_n_dst_zero_safe():
    """[Major-2] Verify CUDA ops handle n_dst == 0 / empty tensors without launching zero grids."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    from pufferlib.prediction.smart.attention_layer import AttentionLayer

    layer = AttentionLayer(
        hidden_dim=64, num_heads=4, head_dim=16, dropout=0.0, bipartite=False, has_pos_emb=True
    ).cuda().eval()
    w = layer.pack_eval_weights()

    empty_edges = torch.empty((2, 0), dtype=torch.long, device="cuda")
    dst_ptr, src_sorted, perm = torch.ops.pufferlib.build_csr_cuda(empty_edges, 0)
    assert dst_ptr.shape == (1,) and src_sorted.numel() == 0 and perm.numel() == 0

    x_empty = torch.empty((0, 64), dtype=torch.float32, device="cuda")
    r_empty = torch.empty((0, 64), dtype=torch.float32, device="cuda")
    out, kv = torch.ops.pufferlib.smart_attn_layer_eval(
        x_empty, None, None, r_empty, dst_ptr, src_sorted, w, 4, 16, 0.25, True, True, True
    )
    assert out.shape == (0, 64)
    assert kv.shape == (0, 128)

    # Empty step and full eval
    all_w = w + w + w
    kv_t = [torch.empty((0, 4, 128), dtype=torch.float32, device="cuda")]
    pt2a_kv = [torch.empty((4, 128), dtype=torch.float32, device="cuda")]
    out_step = torch.ops.pufferlib.smart_decoder_step_eval(
        x_empty, kv_t, pt2a_kv, 0, 1, False,
        r_empty, dst_ptr, src_sorted,
        r_empty, dst_ptr, src_sorted,
        r_empty, dst_ptr, src_sorted,
        all_w, 1, 4, 16, 0.25,
    )
    assert out_step.shape == (0, 64)

    feat_empty = torch.empty((0, 3, 64), dtype=torch.float32, device="cuda")
    out_full = torch.ops.pufferlib.smart_decoder_full_eval(
        feat_empty, pt2a_kv, [],
        r_empty, dst_ptr, src_sorted,
        r_empty, dst_ptr, src_sorted,
        r_empty, dst_ptr, src_sorted,
        all_w, 1, 4, 16, 0.25,
    )
    assert out_full.shape == (0, 3, 64)

    # Empty compute_puff_advantage
    z0 = torch.empty((0, 5), dtype=torch.float32, device="cuda")
    z0h = torch.empty((0, 4), dtype=torch.float32, device="cuda")
    torch.ops.pufferlib.compute_puff_advantage(z0, z0, z0, z0h, z0h, z0h, 0.98, 0.95, 1.0, 1.0)
    torch.cuda.synchronize()


def test_wosac_interaction_corner_rounding_factor_one_exact():
    """[Major-4] Verify compute_distance_to_nearest_object is exact for corner_rounding_factor == 1.0 and 0.0."""
    from pufferlib.ocean.benchmark import interaction_features as ifeat

    torch.manual_seed(321)
    N, R, T = 12, 3, 15
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cx = torch.randn(N, R, T, device=device) * 8.0
    cy = torch.randn(N, R, T, device=device) * 8.0
    cx[1] = cx[0] + 2.0
    cy[1] = cy[0] + 0.5
    length = torch.full((N, R), 4.8, device=device)
    width = torch.full((N, R), 2.0, device=device)
    heading = torch.rand(N, R, T, device=device) * 6.283185
    valid = torch.ones(N, R, T, dtype=torch.bool, device=device)
    eval_mask = torch.ones(N, dtype=torch.bool, device=device)

    for crf in (0.0, 0.7, 1.0):
        ref = ifeat.compute_signed_distances(
            cx, cy, length, width, heading, valid, eval_mask, corner_rounding_factor=crf
        ).min(dim=1).values
        fast = ifeat.compute_distance_to_nearest_object(
            cx, cy, length, width, heading, valid, eval_mask, corner_rounding_factor=crf
        )
        assert torch.allclose(fast, ref, atol=1e-5, rtol=1e-5), f"crf={crf} max diff {(fast - ref).abs().max()}"


def test_binary_map_bounds_checks_no_segfault(tmp_path: Path):
    """[Minor-1] Corrupted, truncated, negative-size, and legacy pre-exit_lanes .bin maps raise cleanly without crash."""
    from pufferlib.ocean.drive.drive import Drive

    bad_dir = tmp_path / "testing"
    bad_dir.mkdir(parents=True, exist_ok=True)
    obs_buf = np.zeros((1, 1151), dtype=np.float32)

    # 1. Truncated header
    p_trunc = bad_dir / "map_000000.bin"
    p_trunc.write_bytes(b"\x00" * 8)
    with pytest.raises(OSError):
        binding.init_obs_env(str(p_trunc), obs_buf)
    with pytest.raises((ValueError, RuntimeError)):
        Drive(num_agents=1, num_maps=1, data_root=str(tmp_path), split="testing")

    # 2. Huge / bogus array_size claiming 10^9 elements in a 64-byte file
    p_huge = bad_dir / "map_000001.bin"
    # sdc=-1, n_ttp=0, n_obj=1, n_road=0, sid=0, type=1, id=1, array_size=1_000_000_000
    p_huge.write_bytes(struct.pack("<8i", -1, 0, 1, 0, 0, 1, 1, 1_000_000_000) + b"\x00" * 32)
    with pytest.raises(OSError):
        binding.init_obs_env(str(p_huge), obs_buf)

    # 3. Negative num_exit_lanes
    p_neg_exit = bad_dir / "map_000002.bin"
    # sdc=-1, n_ttp=0, n_obj=0, n_road=1, sid=0, type=4, id=1, array_size=0, 6 floats + mark_as_expert + num_exit=-5
    p_neg_exit.write_bytes(struct.pack("<8i6f2i", -1, 0, 0, 1, 0, 4, 1, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, -5))
    with pytest.raises(OSError):
        binding.init_obs_env(str(p_neg_exit), obs_buf)

    # 4. Legacy bundled pre-exit_lanes map_000.bin (must raise cleanly instead of SIGSEGV)
    repo_root = Path(__file__).resolve().parents[1]
    legacy_map = repo_root / "src" / "pufferlib" / "resources" / "drive" / "binaries" / "map_000.bin"
    if legacy_map.exists():
        with pytest.raises(OSError):
            binding.init_obs_env(str(legacy_map), obs_buf)


def test_tfrecord_crc32c_validation(tmp_path: Path):
    """[Minor-2] Verify real masked CRC32C validation catches corrupted length/data records."""
    repo_root = Path(__file__).resolve().parents[1]
    tfr_path = repo_root / "data_utils" / "womd" / "tfrecord_reader.py"
    spec = importlib.util.spec_from_file_location("tfrecord_reader_crc", tfr_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    # Standard Castagnoli CRC32C check value
    assert mod.crc32c(b"123456789") == 0xE3069283

    payload = b"behavior-benchX-tfrecord-payload"
    len_bytes = struct.pack("<Q", len(payload))
    len_crc = mod.masked_crc32c(len_bytes)
    data_crc = mod.masked_crc32c(payload)
    valid_rec = len_bytes + struct.pack("<I", len_crc) + payload + struct.pack("<I", data_crc)

    f_ok = tmp_path / "ok.tfrecord"
    f_ok.write_bytes(valid_rec)
    assert list(mod.iter_tfrecord(f_ok)) == [payload]

    # Corrupt length CRC
    f_bad_len = tmp_path / "bad_len.tfrecord"
    f_bad_len.write_bytes(len_bytes + struct.pack("<I", len_crc ^ 1) + payload + struct.pack("<I", data_crc))
    with pytest.raises(ValueError, match="length CRC32C mismatch"):
        list(mod.iter_tfrecord(f_bad_len, verify_crc=True))
    assert list(mod.iter_tfrecord(f_bad_len, verify_crc=False)) == [payload]

    # Corrupt payload CRC
    f_bad_data = tmp_path / "bad_data.tfrecord"
    f_bad_data.write_bytes(len_bytes + struct.pack("<I", len_crc) + payload + struct.pack("<I", data_crc ^ 1))
    with pytest.raises(ValueError, match="payload CRC32C mismatch"):
        list(mod.iter_tfrecord(f_bad_data, verify_crc=True))
    assert list(mod.iter_tfrecord(f_bad_data, verify_crc=False)) == [payload]


def test_trajectory_tokenizer_mutated_codebook_no_stale_cache():
    """[Minor-3] In-place mutation of a custom codebook must never return stale cached tokens."""
    from pufferlib.prediction.trajectory_tokenizer import cal_polygon_contour, match_tokens

    rng = np.random.default_rng(2026)
    T = 16
    pos = np.stack([np.linspace(0.0, 15.0, T), np.zeros(T)], axis=-1).astype(np.float64)[None, :, :]
    head = np.zeros((1, T), dtype=np.float64)
    valid = np.ones((1, T), dtype=bool)
    cb = rng.normal(scale=2.0, size=(32, 4, 2)).astype(np.float32)

    def _ref_match(codebook: np.ndarray) -> np.ndarray:
        c0 = cal_polygon_contour(pos[0, 0:1, 0], pos[0, 0:1, 1], head[0, 0:1], 2.0, 4.8)[0]
        c1 = cal_polygon_contour(pos[0, 5:6, 0], pos[0, 5:6, 1], head[0, 5:6], 2.0, 4.8)[0]
        local = c1 - pos[0, 0]
        dists = np.linalg.norm(codebook.astype(np.float64) - local[None, :, :], axis=-1).sum(axis=-1)
        _ = c0
        return int(np.argmin(dists))

    tok1, _ = match_tokens(pos, head, valid, cb, shift=5)
    assert int(tok1[0, 0]) == _ref_match(cb)

    # Mutate codebook in place (same id(cb)) so token 17 becomes exact match for step 0->5
    c_target = cal_polygon_contour(pos[0, 5:6, 0], pos[0, 5:6, 1], head[0, 5:6], 2.0, 4.8)[0] - pos[0, 0]
    cb[17] = c_target.astype(np.float32)
    tok2, _ = match_tokens(pos, head, valid, cb, shift=5)
    assert int(tok2[0, 0]) == 17
    assert int(tok2[0, 0]) == _ref_match(cb)


def test_native_muon_optimizer_with_lr_scheduler():
    """Verify PyTorch 2.16 native torch.optim.Muon (2D) + AdamW (non-2D) replaces heavyball."""
    from pufferlib.pufferl import MuonWithAuxAdamW, _build_muon_optimizer

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = torch.nn.Sequential(
        torch.nn.Linear(16, 32),
        torch.nn.LayerNorm(32),
        torch.nn.ReLU(),
        torch.nn.Linear(32, 4),
    ).to(device)
    opt = _build_muon_optimizer(net.parameters(), lr=1e-2, betas=(0.9, 0.999), eps=1e-8)
    assert isinstance(opt, MuonWithAuxAdamW)
    assert isinstance(opt, torch.optim.Optimizer)
    assert opt._muon is not None and opt._adamw is not None
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)

    x = torch.randn(32, 16, device=device)
    y = torch.randn(32, 4, device=device)
    losses = []
    for _ in range(10):
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(net(x), y)
        loss.backward()
        opt.step()
        sched.step()
        losses.append(float(loss.detach().cpu()))
    assert losses[-1] < losses[0]
    assert opt._muon.param_groups[0]["lr"] == pytest.approx(opt.param_groups[0]["lr"])
    assert opt._adamw.param_groups[0]["lr"] == pytest.approx(opt.param_groups[-1]["lr"])

    sd = opt.state_dict()
    opt.load_state_dict(sd)


def test_pure_pytorch_gp_and_protein_sweep():
    """Verify pure-PyTorch Matern32+Linear GP and Protein sweep work without pyro-ppl."""
    import pufferlib.sweep as sw

    torch.manual_seed(17)
    X_tr = torch.linspace(-1.0, 1.0, 48, dtype=torch.float64).reshape(16, 3)
    y_tr = torch.sin(X_tr[:, 0] * 2.0) + 0.25 * X_tr[:, 1]
    X_te = torch.linspace(-0.8, 0.8, 30, dtype=torch.float64).reshape(10, 3)

    model, opt = sw.create_gp(3, scale_length=1.0)
    model.set_data(X_tr, y_tr)
    model.noise = 0.01
    model.eval()
    with torch.no_grad():
        mu0, var0 = model(X_te)
        mu_fc, cov_fc = model(X_te, full_cov=True, noiseless=False)
    assert mu0.shape == (10,) and var0.shape == (10,)
    assert torch.all(var0 >= 0.0)
    assert torch.allclose(mu0, mu_fc, atol=1e-12)
    assert torch.allclose(cov_fc.diagonal(), var0 + 0.01, atol=1e-10)

    model.train()
    losses = sw.train_gp(model, opt, num_steps=50)
    assert losses[-1] < losses[0]
    model.eval()
    with torch.no_grad():
        mu1, var1 = model(X_tr)
    assert float((mu1 - y_tr).abs().max().item()) < 0.15
    assert torch.all(var1 >= 0.0)

    # Verify Protein end-to-end suggest/observe
    sweep_cfg = {
        "method": "Protein",
        "metric": "score",
        "goal": "maximize",
        "downsample": 1,
        "train": {
            "lr": {"distribution": "log_normal", "min": 1e-4, "max": 1e-2, "mean": 1e-3, "scale": 0.5},
            "clip": {"distribution": "uniform", "min": 0.1, "max": 0.4, "mean": 0.2, "scale": 0.5},
        },
    }
    protein = sw.Protein(sweep_cfg, suggestions_per_pareto=16)
    fill = {"train": {"lr": 1e-3, "clip": 0.2}}
    sug0, _ = protein.suggest(fill)
    protein.observe(sug0, 0.5, 1.0)
    sug1, _ = protein.suggest(fill)
    assert 1e-4 <= sug1["train"]["lr"] <= 1e-2
    assert 0.1 <= sug1["train"]["clip"] <= 0.4


def test_pure_pytorch_smart_graph_data_and_model(tmp_path: Path):
    """Verify PyG-free HeteroData/Batch/utils and SMART forward/backward/inference on single and batched graphs."""
    from pufferlib.prediction.dataset import WaymoBinaryDataset
    from pufferlib.prediction.smart.graph_data import Batch, coalesce, dense_to_sparse, subgraph
    from pufferlib.prediction.smart.prediction_model import PredictionModel
    from pufferlib.prediction.smart.utils import merge_edges

    # 1. Verify sparse utilities
    adj = torch.tensor([[[0, 1, 0], [0, 0, 1], [1, 0, 0]]], dtype=torch.bool)
    ei, ea = dense_to_sparse(adj)
    assert torch.equal(ei, torch.tensor([[0, 1, 2], [1, 2, 0]]))
    assert ea.all()

    sub_ei, _ = subgraph(torch.tensor([True, True, False]), ei)
    assert torch.equal(sub_ei, torch.tensor([[0], [1]]))

    dup_ei = torch.tensor([[1, 0, 1], [2, 1, 2]])
    dup_attr = torch.tensor([2.0, 3.0, 5.0])
    c_ei, c_attr = coalesce(dup_ei, dup_attr, reduce="add")
    assert torch.equal(c_ei, torch.tensor([[0, 1], [1, 2]]))
    assert torch.allclose(c_attr, torch.tensor([3.0, 7.0]))
    m_ei, m_attr = merge_edges([dup_ei[:, :2], dup_ei[:, 2:]], [dup_attr[:2], dup_attr[2:]])
    assert torch.equal(m_ei, c_ei) and torch.allclose(m_attr, c_attr)

    # 2. Build synthetic binary scenario -> HeteroData -> Batch -> SMART forward/backward/inference
    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True, exist_ok=True)
    _write_synthetic_pdm_map(split_dir / "map_000000.bin")
    _write_synthetic_pdm_map(split_dir / "map_000001.bin")

    ds = WaymoBinaryDataset(data_dir=str(tmp_path), split="testing")
    d0, d1 = ds[0], ds[1]
    batch = Batch.from_data_list([d0, d1])
    assert batch.num_graphs == 2
    assert batch["agent"]["batch"].shape[0] == d0["agent"]["num_nodes"] + d1["agent"]["num_nodes"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(12)
    model = PredictionModel(
        {
            "hidden_dim": 64,
            "num_map_layers": 1,
            "num_agent_layers": 2,
            "num_heads": 4,
            "head_dim": 16,
            "dropout": 0.0,
            "hist_drop_prob": 0.0,
        }
    ).to(device)

    model.train()
    pred = model(batch.clone().to(device))
    loss = model.compute_loss(pred)["loss"]
    loss.backward()
    assert torch.isfinite(loss)

    model.eval()
    with torch.no_grad():
        inf_b1 = model.inference(d0.clone().to(device), greedy=True, max_steps=10)
        inf_b2 = model.inference(batch.clone().to(device), greedy=True, max_steps=10)
    assert torch.isfinite(inf_b1["pred_traj"]).all()
    assert torch.isfinite(inf_b2["pred_traj"]).all()
    n0 = d0["agent"]["num_nodes"]
    assert torch.allclose(inf_b1["pred_traj"], inf_b2["pred_traj"][:n0], atol=1e-4)


def test_pettingzoo_free_multiagent_and_external_parallel_env():
    """Verify Multiagent and PettingZooPufferEnv work without pettingzoo and preserve external ParallelEnv close()."""
    import pufferlib.emulation
    from pufferlib.ocean.sanity import Multiagent

    ma = Multiagent()
    assert isinstance(ma.metadata, dict)
    assert ma.unwrapped is ma
    assert ma.num_agents == 2 and ma.max_num_agents == 2

    puf = pufferlib.emulation.PettingZooPufferEnv(env=ma)
    obs, _ = puf.reset()
    assert set(obs.keys()) == {1, 2}
    _, rew, term, _, _ = puf.step({1: 0, 2: 1})
    assert rew[1] == 1 and rew[2] == 1
    assert term[1] and term[2]
    puf.close()

    # Verify external third-party ParallelEnv duck-typed protocol & close() forwarding
    closed = {"flag": False}

    class _ExternalParallelEnv:
        metadata: ClassVar[dict[str, object]] = {"render_modes": [], "name": "ext_v0"}

        def __init__(self):
            self.possible_agents = ["a", "b"]
            self.agents = ["a", "b"]
            self.render_mode = None

        def observation_space(self, agent):
            return gymnasium.spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        def action_space(self, agent):
            return gymnasium.spaces.Discrete(3)

        def reset(self, seed=None):
            self.agents = list(self.possible_agents)
            return {a: np.zeros(2, dtype=np.float32) for a in self.agents}, {}

        def step(self, actions):
            return (
                {a: np.ones(2, dtype=np.float32) for a in self.agents},
                dict.fromkeys(self.agents, 1.0),
                dict.fromkeys(self.agents, True),
                dict.fromkeys(self.agents, False),
                {a: {} for a in self.agents},
            )

        def close(self):
            closed["flag"] = True

    ext_puf = pufferlib.emulation.PettingZooPufferEnv(env=_ExternalParallelEnv())
    ext_puf.reset()
    ext_puf.step({"a": 0, "b": 1})
    ext_puf.close()
    assert closed["flag"] is True


def test_removed_dependencies_not_imported():
    """Verify removed dependencies are never imported by core BehaviorBenchX modules."""
    for mod in (
        "pufferlib",
        "pufferlib.pufferl",
        "pufferlib.sweep",
        "pufferlib.ocean.sanity",
        "pufferlib.prediction.smart.prediction_model",
        "pufferlib.planning.smart",
        "pufferlib.ocean.benchmark.eval_realism",
    ):
        importlib.import_module(mod)
    for forbidden in ("heavyball", "pyro", "torch_geometric", "wandb", "pettingzoo", "torchmetrics"):
        assert forbidden not in sys.modules, f"Forbidden dependency imported: {forbidden}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_smart_fused_csr_rel_feat_and_fourier_cuda_ops():
    """Verify fused CSR+geometry and FourierEmbedding CUDA ops match reference and handle empty tensors."""
    import pufferlib._C  # noqa: F401
    from pufferlib.prediction.smart.fourier_embedding import FourierEmbedding
    from pufferlib.prediction.smart.radius_ops import radius, radius_graph
    from pufferlib.prediction.smart.utils import angle_between_2d_vectors, wrap_angle

    torch.manual_seed(77)
    device = torch.device("cuda")

    # 1. radius_2d_csr_rel_feat_cuda: bipartite multi-graph + 3D positions
    pos_s = torch.randn(60, 3, device=device) * 25.0
    head_s = torch.randn(60, device=device) * 4.0
    pos_d = torch.randn(30, 3, device=device) * 25.0
    head_d = torch.randn(30, device=device) * 4.0
    hvec_d = torch.stack([head_d.cos(), head_d.sin()], dim=-1)
    ptr_s = torch.tensor([0, 25, 60], dtype=torch.int64, device=device)
    ptr_d = torch.tensor([0, 12, 30], dtype=torch.int64, device=device)

    dp, ss, rf = torch.ops.pufferlib.radius_2d_csr_rel_feat_cuda(
        pos_s, head_s, pos_d, head_d, hvec_d, ptr_s, ptr_d, 40.0, 0, False
    )
    ei = radius(x=pos_d[:, :2], y=pos_s[:, :2], r=40.0, max_num_neighbors=300, ptr_x=ptr_d, ptr_y=ptr_s)
    dp_ref, ss_ref, perm_ref = torch.ops.pufferlib.build_csr_cuda(ei, 30)
    rel_pos = pos_s[ei[0], :2] - pos_d[ei[1], :2]
    rel_h = wrap_angle(head_s[ei[0]] - head_d[ei[1]])
    rf_ref = torch.stack(
        [torch.norm(rel_pos, p=2, dim=-1), angle_between_2d_vectors(hvec_d[ei[1]], rel_pos), rel_h], dim=-1
    ).index_select(0, perm_ref)
    assert torch.equal(dp, dp_ref)
    assert torch.equal(ss, ss_ref)
    assert torch.allclose(rf, rf_ref, atol=1e-5, rtol=1e-5)

    # 1b. self-graph exclusion + empty cases (num_dst=0, E=0)
    dp_a, ss_a, rf_a = torch.ops.pufferlib.radius_2d_csr_rel_feat_cuda(
        pos_d[:, :2], head_d, pos_d[:, :2], head_d, hvec_d, ptr_d, ptr_d, 35.0, 300, True
    )
    ei_a = radius_graph(x=pos_d[:, :2], r=35.0, loop=False, max_num_neighbors=300, ptr=ptr_d)
    dp_a_ref, ss_a_ref, _ = torch.ops.pufferlib.build_csr_cuda(ei_a, 30)
    assert torch.equal(dp_a, dp_a_ref)
    assert torch.equal(ss_a, ss_a_ref)
    assert rf_a.shape == (ss_a.numel(), 3)

    dp_e, ss_e, rf_e = torch.ops.pufferlib.radius_2d_csr_rel_feat_cuda(
        pos_s[:0], head_s[:0], pos_d[:0], head_d[:0], hvec_d[:0],
        torch.tensor([0, 0], dtype=torch.int64, device=device),
        torch.tensor([0, 0], dtype=torch.int64, device=device),
        10.0, 300, False,
    )
    assert dp_e.shape == (1,) and ss_e.numel() == 0 and rf_e.shape == (0, 3)

    dp_z, ss_z, rf_z = torch.ops.pufferlib.radius_2d_csr_rel_feat_cuda(
        pos_s, head_s, pos_d, head_d, hvec_d, ptr_s, ptr_d, 1e-6, 0, False
    )
    assert int(dp_z[-1].item()) == 0 and ss_z.numel() == 0 and rf_z.shape == (0, 3)

    # 2. temporal_csr_rel_feat_cuda: 3D pos + empty cases
    num_agents, num_tokens = 24, 14
    mask = torch.rand(num_agents, num_tokens, device=device) > 0.35
    pos_a = torch.randn(num_agents, num_tokens, 3, device=device) * 20.0
    head_a = torch.randn(num_agents, num_tokens, device=device) * 3.0
    r_start, q = 3, 9
    hvq = torch.stack([head_a[:, q].cos(), head_a[:, q].sin()], dim=-1)
    dpt, sst, rft = torch.ops.pufferlib.temporal_csr_rel_feat_cuda(mask[:, r_start:q], pos_a, head_a, hvq, r_start, q)
    assert int(dpt[-1].item()) == sst.numel()
    a_ids, rel_r = mask[:, r_start:q].nonzero(as_tuple=True)
    abs_r = rel_r + r_start
    rp = pos_a[a_ids, abs_r, :2] - pos_a[a_ids, q, :2]
    rh = wrap_angle(head_a[a_ids, abs_r] - head_a[a_ids, q])
    rft_ref = torch.stack([torch.norm(rp, p=2, dim=-1), angle_between_2d_vectors(hvq[a_ids], rp), rh, (abs_r - q).float()], dim=-1)
    assert torch.equal(sst, (a_ids * (q - r_start) + rel_r).to(torch.int32))
    assert torch.allclose(rft, rft_ref, atol=1e-5, rtol=1e-5)

    dpt_z, sst_z, rft_z = torch.ops.pufferlib.temporal_csr_rel_feat_cuda(
        torch.zeros(num_agents, 4, dtype=torch.bool, device=device), pos_a, head_a, hvq, 0, 4
    )
    assert int(dpt_z[-1].item()) == 0 and sst_z.numel() == 0 and rft_z.shape == (0, 4)

    # 3. fourier_embed_eval_cuda: standard + large inputs (full-range sincosf) + empty + eval-with-grad
    fe = FourierEmbedding(input_dim=4, hidden_dim=64, num_freq_bands=32).to(device).eval()
    c_in = torch.randn(512, 4, device=device) * 50.0
    with torch.enable_grad():
        c_req = c_in.clone().requires_grad_(True)
        y_ref = fe(continuous_inputs=c_req)
        y_ref.sum().backward()
        assert c_req.grad is not None and torch.isfinite(c_req.grad).all()
    with torch.no_grad():
        y_cuda = fe(continuous_inputs=c_in)
        y_empty = fe(continuous_inputs=c_in[:0])
    assert torch.allclose(y_cuda, y_ref.detach(), atol=1e-5, rtol=1e-5)
    assert y_empty.shape == (0, 64)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_smart_decoder_step_eval_empty_window_writes_cache():
    """Verify smart_decoder_step_eval writes kv_t_caches[:, q] even when win_len == 0 (r_start == q)."""
    import pufferlib._C  # noqa: F401
    from pufferlib.prediction.smart.attention_layer import AttentionLayer

    torch.manual_seed(123)
    device = torch.device("cuda")
    num_layers, num_heads, head_dim, hidden = 2, 4, 8, 64
    hd = num_heads * head_dim
    num_agents, num_map, t_cap = 6, 10, 8
    scale = head_dim**-0.5

    t_layers = [AttentionLayer(hidden, num_heads, head_dim, 0.0, False, True).to(device).eval() for _ in range(num_layers)]
    p_layers = [AttentionLayer(hidden, num_heads, head_dim, 0.0, True, True).to(device).eval() for _ in range(num_layers)]
    a_layers = [AttentionLayer(hidden, num_heads, head_dim, 0.0, False, True).to(device).eval() for _ in range(num_layers)]

    all_weights = []
    for i in range(num_layers):
        all_weights.extend(t_layers[i].pack_eval_weights())
        all_weights.extend(p_layers[i].pack_eval_weights())
        all_weights.extend(a_layers[i].pack_eval_weights())

    x_pt = torch.randn(num_map, hidden, device=device)
    pt2a_kv_packed = [layer.precompute_kv_packed(x_pt) for layer in p_layers]
    h_q = torch.randn(num_agents, hidden, device=device)

    # Fill kv_t_caches with NaNs to verify slot q=0 is overwritten cleanly when win_len == 0
    kv_t_caches = [torch.full((num_agents, t_cap, 2 * hd), float("nan"), device=device) for _ in range(num_layers)]

    empty_ptr = torch.zeros(num_agents + 1, dtype=torch.int32, device=device)
    empty_src = torch.empty(0, dtype=torch.int32, device=device)
    empty_r = torch.empty((0, hidden), dtype=torch.float32, device=device)

    with torch.no_grad():
        out_cuda = torch.ops.pufferlib.smart_decoder_step_eval(
            h_q,
            kv_t_caches,
            pt2a_kv_packed,
            0,  # r_start == q -> win_len == 0
            0,  # q == 0
            True,  # write_cache == True
            empty_r,
            empty_ptr,
            empty_src,
            empty_r,
            empty_ptr,
            empty_src,
            empty_r,
            empty_ptr,
            empty_src,
            all_weights,
            num_layers,
            num_heads,
            head_dim,
            scale,
        )

    # Compare both output and written cache slot 0 against pure PyTorch layers
    empty_ei = torch.empty((2, 0), dtype=torch.long, device=device)
    empty_kv = (
        torch.empty((0, num_heads, head_dim), device=device),
        torch.empty((0, num_heads, head_dim), device=device),
    )
    h_ref = h_q
    with torch.enable_grad():
        for i in range(num_layers):
            expected_kv = t_layers[i].precompute_kv_packed(h_ref).detach()
            assert torch.isfinite(kv_t_caches[i][:, 0]).all(), f"Layer {i} kv_t_cache[:, 0] was not written!"
            assert torch.allclose(kv_t_caches[i][:, 0], expected_kv, atol=1e-5, rtol=1e-5)
            h_ref = t_layers[i](h_ref, empty_r, empty_ei, precomputed_kv=empty_kv)
            p_kv = p_layers[i].precompute_kv(x_pt)
            h_ref = p_layers[i](h_ref, empty_r, empty_ei, precomputed_kv=p_kv)
            h_ref = a_layers[i](h_ref, empty_r, empty_ei)

    assert torch.allclose(out_cuda, h_ref.detach(), atol=1e-5, rtol=1e-5)


def test_map_tokenizer_antiparallel_torch_atan2_parity():
    """Verify interpolate_polyline headings match torch.atan2 bit-for-bit on anti-parallel lanes."""
    from pufferlib.prediction.map_tokenizer import interpolate_polyline

    # Anti-parallel (-x and -y) segments (<=10m point spacing so segments stay unsplit)
    polylines = [
        np.array([[25.0 - 5.0 * i, 5.0] for i in range(6)], dtype=np.float32),
        np.array([[3574.9395 - 5.0 * i, 5287.5645] for i in range(6)], dtype=np.float32),
        np.array([[25.0 - 5.0 * i, 5.0 + (-1e-7 if i % 2 else 0.0)] for i in range(6)], dtype=np.float32),
        np.array([[0.0, 25.0 - 5.0 * i] for i in range(6)], dtype=np.float32),
    ]
    for pts in polylines:
        chunks = interpolate_polyline(pts, distance=0.5, split_distance=5.0)
        assert chunks is not None and chunks.shape[0] > 0
        # Recompute reference headings directly with torch.atan2 on float32 interpolated points
        diffs = np.diff(pts.astype(np.float64), axis=0)
        seglens = np.sqrt((diffs**2).sum(axis=1))
        dist_along = np.concatenate([[0.0], np.cumsum(seglens)])
        new_dist = np.append(np.arange(0.0, dist_along[-1], 0.5), dist_along[-1])
        new_xy = torch.from_numpy(
            np.stack([np.interp(new_dist, dist_along, pts[:, 0]), np.interp(new_dist, dist_along, pts[:, 1])], axis=1)
        ).float()
        ref_h = torch.atan2(new_xy[1:, 1] - new_xy[:-1, 1], new_xy[1:, 0] - new_xy[:-1, 0])
        ref_h = torch.cat([ref_h, ref_h[-1:]])
        # Every full chunk's 3 sampled points [0, 5, 10] must match torch.atan2 bit-for-bit (0 ±pi flips)
        for k in range(chunks.shape[0]):
            base = k * 10
            if base + 10 < new_xy.shape[0]:
                expected = ref_h[[base, base + 5, base + 10]]
                assert torch.equal(chunks[k, :, 2], expected)


def test_wosac_c_native_rollout_and_sim_valid_exact(tmp_path: Path, monkeypatch):
    """Verify vec_rollout_c_native and vectorized _detect_sim_valid match Python sequential stepping bit-for-bit."""
    from pufferlib.evaluation.config import ActionConfig
    from pufferlib.ocean.benchmark.eval_realism import _create_all_agent_planner, _detect_sim_valid, _evaluate_batch
    from pufferlib.ocean.drive.drive import Drive, save_map_binary

    # 1. Edge cases for _detect_sim_valid
    x_cases = np.array(
        [
            [0.0, 1.0, 2.0, 3.0, 4.0],
            [-10000.0, 0.0, 1.0, 2.0, 3.0],
            [10.0, 11.0, -10000.0, 12.0, 13.0],
            [10.0, 12.0, 5020.0, 15.0, 16.0],
            [0.0, 4999.0, 5000.0, 5000.5, 0.0],
        ],
        dtype=np.float32,
    )
    ref_valid = np.ones_like(x_cases, dtype=bool)
    for i in range(x_cases.shape[0]):
        x0 = x_cases[i, 0]
        if x0 < -9000:
            ref_valid[i, :] = False
            continue
        for t in range(1, x_cases.shape[1]):
            xt = x_cases[i, t]
            if xt < -9000 or abs(xt - x0) > 5000:
                ref_valid[i, t:] = False
                break
    assert np.array_equal(_detect_sim_valid(x_cases), ref_valid)

    # 2. Multi-map C-native rollout parity against sequential Python loop
    t_len = 91
    map_dir = tmp_path / "maps"
    (map_dir / "validation").mkdir(parents=True)
    for m_idx in range(4):
        map_data = {
            "metadata": {"sdc_track_index": 0, "tracks_to_predict": [{"track_index": 0}]},
            "objects": [
                {
                    "id": 1 + j,
                    "type": "vehicle",
                    "position": [{"x": float(t) * (0.4 + 0.05 * j) + j * 15.0, "y": float(m_idx) * 3.5, "z": 0.0} for t in range(t_len)],
                    "velocity": [{"x": 4.0 + 0.5 * j, "y": 0.0, "z": 0.0} for _ in range(t_len)],
                    "heading": [0.0] * t_len,
                    "valid": [1] * t_len,
                    "width": 2.0,
                    "length": 4.5,
                    "height": 1.5,
                    "goalPosition": {"x": 80.0 + j * 15.0, "y": float(m_idx) * 3.5, "z": 0.0},
                    "mark_as_expert": False,
                }
                for j in range(3)
            ],
            "roads": [
                {
                    "id": 100,
                    "type": "lane",
                    "geometry": [{"x": float(k) * 5.0 - 10.0, "y": float(m_idx) * 3.5, "z": 0.0} for k in range(30)],
                    "exit_lanes": [],
                }
            ],
        }
        save_map_binary(map_data, str(map_dir / "validation" / f"map_{m_idx:06d}.bin"), m_idx)

    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(map_dir))
    ac = ActionConfig()
    for ptype in ("idm", "constant_velocity"):
        env = Drive(
            map_id=-1,
            num_maps=4,
            num_agents=64,
            episode_length=91,
            init_steps=10,
            control_mode="control_vehicles",
            init_mode="create_all_valid",
            goal_behavior=0,
            dynamics_model="classic",
            action_type="continuous",
            resample_frequency=0,
            split="validation",
            use_all_maps=True,
        )
        try:
            _, fast_sim, fast_valid, _, _ = _evaluate_batch(env, ptype, {}, ac, 4, 30, 91)

            # Reference sequential Python stepping
            obs, _ = env.reset()
            total_agents = env.num_agents
            ref_sim = {
                k: np.zeros((total_agents, 4, 30), dtype=np.int32 if k == "id" else np.float32)
                for k in ("x", "y", "z", "heading", "id")
            }
            step_fns = [
                _create_all_agent_planner(ptype, {}, env, env.agent_offsets[i + 1] - env.agent_offsets[i], ac, 91, map_env_index=i)
                for i in range(env.num_envs)
            ]
            for r in range(4):
                obs, _ = env.reset()
                for fn in step_fns:
                    fn.reset()
                for s in range(30):
                    st = env.get_global_agent_state()
                    for k, arr in ref_sim.items():
                        arr[:, r, s] = st[k][:total_agents]
                    acts = np.zeros((total_agents, 2), dtype=np.float32)
                    for i, fn in enumerate(step_fns):
                        cur, nxt = env.agent_offsets[i], env.agent_offsets[i + 1]
                        ma = np.atleast_2d(fn(s, np.atleast_2d(obs[cur:nxt])))
                        acts[cur : cur + min(ma.shape[0], nxt - cur)] = ma[: nxt - cur]
                    obs, *_ = env.step(acts[:total_agents])

            for k in ("x", "y", "z", "heading", "id"):
                assert np.array_equal(fast_sim[k], ref_sim[k]), f"{ptype} {k} mismatch"
            assert np.array_equal(fast_valid, _detect_sim_valid(ref_sim["x"]))
        finally:
            env.close()


def test_smart_cpp_tokenizers_and_dataset_vectorized_parity(tmp_path: Path):
    """Verify C++ batched polyline interpolation, map/motion token matching & vectorized dataset fill/heading cleaning."""
    import math

    from pufferlib.ocean.drive.drive import save_map_binary
    from pufferlib.prediction.binary_reader import read_binary_scenario
    from pufferlib.prediction.dataset import WaymoBinaryDataset
    from pufferlib.prediction.map_tokenizer import _interpolate_polyline_np, load_map_codebook, tokenize_roads
    from pufferlib.prediction.trajectory_tokenizer import load_motion_codebook, match_tokens

    # 1. C++ interpolate_polylines_batch & match_map_tokens_cpu vs numpy reference on anti-parallel + empty roads
    cb = load_map_codebook()
    roads = [
        {"type": 4, "polyline_x": np.array([25.0 - 5.0 * i for i in range(6)], dtype=np.float32), "polyline_y": np.full(6, 5.0, dtype=np.float32)},
        {"type": 5, "polyline_x": np.array([0.0], dtype=np.float32), "polyline_y": np.array([0.0], dtype=np.float32)},
        {"type": 6, "polyline_x": np.array([0.0, 2.0, 4.0, 20.0, 22.0, 24.0], dtype=np.float32), "polyline_y": np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float32)},
        {"type": 7, "polyline_x": np.array([0.0, 1.0], dtype=np.float32), "polyline_y": np.array([0.0, 1.0], dtype=np.float32)},
    ]
    res_fast = tokenize_roads(roads, cb)
    ref_chunks = []
    for r in roads:
        if r["type"] in {4, 5, 6, 8}:
            c = _interpolate_polyline_np(r["polyline_x"], r["polyline_y"])
            if c is not None:
                ref_chunks.append(c)
    ref_cat = np.concatenate(ref_chunks, axis=0)
    assert res_fast["pt_token"]["position"].shape[0] == ref_cat.shape[0]
    assert np.allclose(res_fast["pt_token"]["position"][:, :2].numpy(), ref_cat[:, 0, :2], atol=1e-6)
    ori_diff = np.abs(res_fast["pt_token"]["orientation"].numpy() - ref_cat[:, 0, 2])
    assert int((ori_diff > 1.0).sum()) == 0
    assert float(ori_diff.max()) < 1e-6

    # 2. C++ match_tokens_step_cpu vs exact brute-force 4-corner L2
    mcb = load_motion_codebook()["token"]["veh"]
    rng = np.random.default_rng(7)
    pos = np.cumsum(rng.normal(0.0, 0.4, size=(12, 21, 2)), axis=1).astype(np.float32)
    head = rng.uniform(-np.pi, np.pi, size=(12, 21)).astype(np.float32)
    valid = np.ones((12, 21), dtype=bool)
    tok_fast, cnt_fast = match_tokens(pos, head, valid, mcb, shift=5)
    assert tok_fast.shape == (12, 4) and cnt_fast.shape == (12, 4, 4, 2)
    # Cross-check step 0 directly against full brute-force 4-corner L2
    cb_f64 = np.asarray(mcb, dtype=np.float64)
    from pufferlib.prediction.trajectory_tokenizer import cal_polygon_contour

    c0 = cal_polygon_contour(pos[:, 5, 0], pos[:, 5, 1], head[:, 5], 2.0, 4.8)
    dx0 = c0[:, :, 0] - pos[:, 0:1, 0].astype(np.float64)
    dy0 = c0[:, :, 1] - pos[:, 0:1, 1].astype(np.float64)
    ct, st = np.cos(head[:, 0]).astype(np.float64), np.sin(head[:, 0]).astype(np.float64)
    ql0 = np.stack([dx0 * ct[:, None] + dy0 * st[:, None], -dx0 * st[:, None] + dy0 * ct[:, None]], axis=-1)
    bf_d = np.sqrt(((ql0[:, None, :, :] - cb_f64[None, :, :, :]) ** 2).sum(axis=-1)).sum(axis=-1)
    assert np.array_equal(tok_fast[:, 0].numpy(), np.argmin(bf_d, axis=1))

    # 3. Vectorized WaymoBinaryDataset invalid fill + heading-jump cleaning vs scalar reference
    t_len = 91
    map_dir = tmp_path / "ds_maps"
    (map_dir / "validation").mkdir(parents=True)
    # Agent 0: valid everywhere; Agent 1: missing leading frames + middle gap + >1.0 rad jump; Agent 2: never valid
    val1 = [0, 0, 1, 1, 0, 0, 1] + [1] * (t_len - 7)
    hd1 = [0.0] * t_len
    hd1[2] = 0.2
    hd1[3] = 0.25
    hd1[6] = 2.0  # jump > 1.0 rad from 0.25 -> must be clamped to 0.25
    hd1[7] = 0.3
    map_data = {
        "metadata": {"sdc_track_index": 0, "tracks_to_predict": [{"track_index": 0}]},
        "objects": [
            {
                "id": 1,
                "type": "vehicle",
                "position": [{"x": float(t) * 0.5, "y": 0.0, "z": 0.0} for t in range(t_len)],
                "velocity": [{"x": 5.0, "y": 0.0, "z": 0.0} for _ in range(t_len)],
                "heading": [0.0] * t_len,
                "valid": [1] * t_len,
                "width": 2.0,
                "length": 4.5,
                "height": 1.5,
                "goalPosition": {"x": 45.0, "y": 0.0, "z": 0.0},
                "mark_as_expert": False,
            },
            {
                "id": 2,
                "type": "vehicle",
                "position": [{"x": 10.0 + float(t) * 0.2, "y": 4.0, "z": 0.0} for t in range(t_len)],
                "velocity": [{"x": 2.0, "y": 0.0, "z": 0.0} for _ in range(t_len)],
                "heading": hd1,
                "valid": val1,
                "width": 2.0,
                "length": 4.5,
                "height": 1.5,
                "goalPosition": {"x": 30.0, "y": 4.0, "z": 0.0},
                "mark_as_expert": False,
            },
            {
                "id": 3,
                "type": "pedestrian",
                "position": [{"x": 0.0, "y": 0.0, "z": 0.0} for _ in range(t_len)],
                "velocity": [{"x": 0.0, "y": 0.0, "z": 0.0} for _ in range(t_len)],
                "heading": [0.0] * t_len,
                "valid": [0] * t_len,
                "width": 0.6,
                "length": 0.6,
                "height": 1.7,
                "goalPosition": {"x": 0.0, "y": 0.0, "z": 0.0},
                "mark_as_expert": False,
            },
        ],
        "roads": [
            {
                "id": 10,
                "type": "lane",
                "geometry": [{"x": float(k) * 5.0, "y": 0.0, "z": 0.0} for k in range(10)],
                "exit_lanes": [],
            }
        ],
    }
    bin_path = map_dir / "validation" / "map_000000.bin"
    save_map_binary(map_data, str(bin_path), 0)
    ds = WaymoBinaryDataset(data_dir=str(map_dir), split="validation", max_files=1)
    item = ds[0]
    h_ag1 = item["agent"]["heading"][1].numpy()
    assert math.isclose(float(h_ag1[0]), 0.2, abs_tol=1e-6)
    assert math.isclose(float(h_ag1[1]), 0.2, abs_tol=1e-6)
    assert math.isclose(float(h_ag1[4]), 0.25, abs_tol=1e-6)
    assert math.isclose(float(h_ag1[5]), 0.25, abs_tol=1e-6)
    assert math.isclose(float(h_ag1[6]), 0.25, abs_tol=1e-6)
    assert math.isclose(float(h_ag1[7]), 0.3, abs_tol=1e-6)
    # Invalid agent 2 must be centered at (0, 0) after centering on center_pos
    assert float(item["agent"]["position"][2].abs().max()) == 0.0
    assert len(read_binary_scenario(str(bin_path))["objects"]) == 3


def test_nuplan_py313_state_index_and_init_obs_env_bounds(tmp_path):
    """Verify Python 3.13 StateIndex slices and init_obs_env buffer-size guard."""
    from pufferlib.ocean.drive import binding
    from pufferlib.ocean.drive.drive import save_map_binary

    if importlib.util.find_spec("nuplan") is not None:
        from pufferlib.nuplan_integration.pdm.utils.pdm_enums import StateIndex

        assert StateIndex.size() == 11
        assert StateIndex.X == 0
        assert StateIndex.HEADING == 2
        assert StateIndex.POINT == slice(0, 2)
        assert StateIndex.STATE_SE2 == slice(0, 3)
        assert StateIndex.VELOCITY_2D == slice(3, 5)
        assert StateIndex.ACCELERATION_2D == slice(5, 7)

        arr = np.zeros((2, 1, StateIndex.size()), dtype=np.float64)
        arr[[0, 1], 0, StateIndex.STATE_SE2] = np.array([1.0, 2.0, 0.5])
        np.testing.assert_allclose(arr[0, 0, :3], [1.0, 2.0, 0.5])

    bin_path = tmp_path / "nuplan_obs_test.bin"
    save_map_binary(
        {
            "objects": [
                {
                    "id": 1,
                    "type": "vehicle",
                    "position": [{"x": float(t), "y": 0.0, "z": 0.0} for t in range(10)],
                    "velocity": [{"x": 1.0, "y": 0.0, "z": 0.0} for _ in range(10)],
                    "heading": [0.0] * 10,
                    "valid": [1] * 10,
                    "width": 2.0,
                    "length": 4.5,
                    "height": 1.5,
                    "goalPosition": {"x": 20.0, "y": 0.0, "z": 0.0},
                    "mark_as_expert": False,
                }
            ],
            "roads": [
                {
                    "id": 10,
                    "type": "lane",
                    "geometry": [{"x": float(k) * 5.0, "y": 0.0, "z": 0.0} for k in range(10)],
                    "exit_lanes": [],
                }
            ],
        },
        str(bin_path),
        0,
    )

    # Stale 1120-float buffer (which previously caused heap overflow) must raise ValueError
    with pytest.raises(ValueError, match="obs array too small"):
        binding.init_obs_env(str(bin_path), np.zeros(1120, dtype=np.float32))

    # Wrong dtype must raise ValueError
    obs_size = (
        binding.EGO_FEATURES_CLASSIC
        + binding.PARTNER_FEATURES * binding.MAX_OBS_PARTNERS
        + binding.ROAD_FEATURES * binding.MAX_ROAD_SEGMENT_OBSERVATIONS
    )
    with pytest.raises(ValueError, match="float32"):
        binding.init_obs_env(str(bin_path), np.zeros(obs_size, dtype=np.float64))

    obs_buf = np.zeros(obs_size, dtype=np.float32)
    handle = binding.init_obs_env(str(bin_path), obs_buf)
    assert handle != 0
    binding.compute_obs_external(
        handle, 0.0, 0.0, 0.0, 2.0, 0.0, 2.0, 4.5, 20.0, 0.0, np.zeros((0, 7), dtype=np.float32)
    )
    assert np.all(np.isfinite(obs_buf))
    assert np.count_nonzero(obs_buf) > 0
    binding.free_obs_env(handle)


def test_map_asset_cache_same_second_same_size_overwrite(tmp_path: Path):
    """Verify g_map_cache detects same-second equal-byte-length overwrites (both in-place and atomic replace)."""
    import os

    from pufferlib.ocean.drive.drive import Drive, save_map_binary

    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True)
    map_path = split_dir / "map_000000.bin"

    def _make_map(x_shift: float, y_shift: float):
        return {
            "objects": [
                {
                    "id": 1,
                    "type": "vehicle",
                    "position": [{"x": x_shift + float(t), "y": y_shift, "z": 0.0} for t in range(91)],
                    "velocity": [{"x": 1.0, "y": 0.0, "z": 0.0} for _ in range(91)],
                    "heading": [0.0] * 91,
                    "valid": [1] * 91,
                    "width": 2.0,
                    "length": 4.5,
                    "height": 1.5,
                    "goalPosition": {"x": x_shift + 90.0, "y": y_shift, "z": 0.0},
                    "mark_as_expert": False,
                }
            ],
            "roads": [
                {
                    "id": 10,
                    "type": "lane",
                    "geometry": [{"x": x_shift + float(k) * 5.0, "y": y_shift, "z": 0.0} for k in range(20)],
                    "exit_lanes": [],
                }
            ],
        }

    def _read_agent0_world_x(root: Path) -> float:
        env = Drive(
            num_agents=1,
            num_maps=1,
            data_root=str(root),
            split="testing",
            action_type="continuous",
            dynamics_model="classic",
            control_mode="control_vehicles",
            goal_behavior=2,
            episode_length=20,
            init_steps=0,
        )
        try:
            env.reset(seed=0)
            st = env.get_global_agent_state()
            return float(st["x"][0])
        finally:
            env.close()

    # 1. Write map_a and warm g_map_cache
    save_map_binary(_make_map(10.0, 2.0), str(map_path), 0)
    size_a = map_path.stat().st_size
    x_a = _read_agent0_world_x(tmp_path)
    assert np.isclose(x_a, 10.0, atol=1e-4)

    # 2. Same-second equal-size IN-PLACE overwrite (preserves inode, may even share coarse tv_nsec)
    save_map_binary(_make_map(250.0, -30.0), str(map_path), 0)
    assert map_path.stat().st_size == size_a
    x_b = _read_agent0_world_x(tmp_path)
    assert np.isclose(x_b, 250.0, atol=1e-4)

    # 3. Same-second equal-size ATOMIC replace (changes inode)
    staging = split_dir / "map_staging.bin"
    save_map_binary(_make_map(-180.0, 45.0), str(staging), 0)
    assert staging.stat().st_size == size_a
    os.replace(staging, map_path)
    x_c = _read_agent0_world_x(tmp_path)
    assert np.isclose(x_c, -180.0, atol=1e-4)

    # 4. Old-mtime file overwritten in-place and rolled back with os.utime (same dev/ino/size/mtime, new ctime)
    old_ts = 1_600_000_000.0
    os.utime(map_path, (old_ts, old_ts))
    x_old = _read_agent0_world_x(tmp_path)
    assert np.isclose(x_old, -180.0, atol=1e-4)
    save_map_binary(_make_map(420.0, -75.0), str(map_path), 0)
    os.utime(map_path, (old_ts, old_ts))
    assert map_path.stat().st_size == size_a
    x_d = _read_agent0_world_x(tmp_path)
    assert np.isclose(x_d, 420.0, atol=1e-4)


def test_cpp_tokenizer_bounds_nan_and_shape_guards():
    """Adversarial boundary tests for interpolate_polylines_batch, match_map_tokens_cpu & match_tokens_step_cpu."""
    import pufferlib._C  # noqa: F401
    from pufferlib.prediction.map_tokenizer import _interpolate_polyline_np

    interp_op = torch.ops.pufferlib.interpolate_polylines_batch
    match_map_op = torch.ops.pufferlib.match_map_tokens_cpu
    match_step_op = torch.ops.pufferlib.match_tokens_step_cpu

    # 1. Non-default (distance=0.5, split_distance=2.0) -> polyline_size=4 (previously OOB at b+10)
    for dist, split_d in ((0.5, 2.0), (0.5, 1.0), (0.5, 1.5), (0.25, 1.5)):
        px = np.array([0.0, 1.5, 3.0], dtype=np.float32)
        py = np.array([0.0, 0.25, 0.5], dtype=np.float32)
        ref = _interpolate_polyline_np(px, py, distance=dist, split_distance=split_d)
        assert ref is not None
        out, counts = interp_op(
            torch.from_numpy(px),
            torch.from_numpy(py),
            torch.tensor([0, len(px)], dtype=torch.int64),
            dist,
            split_d,
        )
        assert int(counts.item()) == ref.shape[0]
        assert out.shape == ref.shape
        assert torch.all(torch.isfinite(out))
        np.testing.assert_allclose(out.numpy(), ref, atol=1e-6)

    # 2. NaN and Inf coordinates must be skipped cleanly without UB or reserve crash
    px_nan = torch.tensor([0.0, float("nan"), 5.0, 0.0, 2.0, 4.0], dtype=torch.float32)
    py_nan = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    offs_nan = torch.tensor([0, 3, 6], dtype=torch.int64)
    out_nan, counts_nan = interp_op(px_nan, py_nan, offs_nan, 0.5, 5.0)
    assert counts_nan.tolist() == [0, 1]
    assert out_nan.shape == (1, 3, 3)
    assert torch.all(torch.isfinite(out_nan))
    assert _interpolate_polyline_np(px_nan[:3].numpy(), py_nan[:3].numpy()) is None

    px_inf = torch.tensor([0.0, float("inf"), 1.0], dtype=torch.float32)
    py_inf = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32)
    out_inf, counts_inf = interp_op(px_inf, py_inf, torch.tensor([0, 3], dtype=torch.int64), 0.5, 5.0)
    assert counts_inf.tolist() == [0]
    assert out_inf.shape == (0, 3, 3)

    # 3. Invalid parameters & out-of-bounds/descending offsets must raise RuntimeError
    ok_px = torch.tensor([0.0, 5.0], dtype=torch.float32)
    ok_py = torch.tensor([0.0, 0.0], dtype=torch.float32)
    ok_off = torch.tensor([0, 2], dtype=torch.int64)
    for bad_dist, bad_split in (
        (0.0, 5.0),
        (-0.5, 5.0),
        (0.5, 0.0),
        (0.5, -2.0),
        (2.0, 1.0),  # polyline_size == 0
        (1.0, 1.5),  # polyline_size == 1 < 2
        (float("nan"), 5.0),
        (0.5, float("inf")),
    ):
        with pytest.raises(RuntimeError):
            interp_op(ok_px, ok_py, ok_off, bad_dist, bad_split)
        with pytest.raises(ValueError):
            _interpolate_polyline_np(ok_px.numpy(), ok_py.numpy(), distance=bad_dist, split_distance=bad_split)

    with pytest.raises(RuntimeError):
        interp_op(ok_px, torch.tensor([0.0], dtype=torch.float32), ok_off, 0.5, 5.0)
    with pytest.raises(RuntimeError):
        interp_op(ok_px, ok_py, torch.tensor([-1, 2], dtype=torch.int64), 0.5, 5.0)
    with pytest.raises(RuntimeError):
        interp_op(ok_px, ok_py, torch.tensor([0, 5], dtype=torch.int64), 0.5, 5.0)
    with pytest.raises(RuntimeError):
        interp_op(ok_px, ok_py, torch.tensor([2, 1], dtype=torch.int64), 0.5, 5.0)

    # 4. match_map_tokens_cpu shape validation
    tf_ok = torch.zeros((2, 6), dtype=torch.float64)
    sf_ok = torch.zeros((4, 6), dtype=torch.float64)
    ssq_ok = torch.zeros((4,), dtype=torch.float64)
    assert match_map_op(tf_ok, sf_ok, ssq_ok).shape == (2,)
    with pytest.raises(RuntimeError):
        match_map_op(torch.zeros((2, 5), dtype=torch.float64), sf_ok, ssq_ok)
    with pytest.raises(RuntimeError):
        match_map_op(tf_ok, torch.zeros((4, 5), dtype=torch.float64), ssq_ok)
    with pytest.raises(RuntimeError):
        match_map_op(tf_ok, sf_ok, torch.zeros((3,), dtype=torch.float64))
    with pytest.raises(RuntimeError):
        match_map_op(tf_ok, sf_ok, torch.zeros((4, 1), dtype=torch.float64))
    with pytest.raises(RuntimeError):
        match_map_op(tf_ok, torch.zeros((0, 6), dtype=torch.float64), torch.zeros((0,), dtype=torch.float64))

    # 5. match_tokens_step_cpu shape validation
    ql_ok = torch.zeros((3, 4, 2), dtype=torch.float64)
    cb_ok = torch.zeros((5, 4, 2), dtype=torch.float64)
    cbs_ok = torch.zeros((5, 2), dtype=torch.float64)
    assert match_step_op(ql_ok, cb_ok, cbs_ok).shape == (3,)
    assert match_step_op(ql_ok.reshape(3, 8), cb_ok.reshape(5, 8), cbs_ok).shape == (3,)
    with pytest.raises(RuntimeError):
        match_step_op(torch.zeros((3, 3, 2), dtype=torch.float64), cb_ok, cbs_ok)
    with pytest.raises(RuntimeError):
        match_step_op(torch.zeros((3, 7), dtype=torch.float64), cb_ok, cbs_ok)
    with pytest.raises(RuntimeError):
        match_step_op(ql_ok, torch.zeros((5, 3, 2), dtype=torch.float64), cbs_ok)
    with pytest.raises(RuntimeError):
        match_step_op(ql_ok, cb_ok, torch.zeros((4, 2), dtype=torch.float64))
    with pytest.raises(RuntimeError):
        match_step_op(ql_ok, cb_ok, torch.zeros((5, 3), dtype=torch.float64))
    with pytest.raises(RuntimeError):
        match_step_op(ql_ok, torch.zeros((0, 4, 2), dtype=torch.float64), torch.zeros((0, 2), dtype=torch.float64))


def test_vec_rollout_c_native_input_validation(tmp_path: Path):
    """Verify vec_rollout_c_native rejects bad dtypes, mismatched/non-3D shapes, read-only/non-contiguous arrays & bad scalars."""
    from pufferlib.ocean.drive import binding
    from pufferlib.ocean.drive.drive import Drive, save_map_binary

    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True)
    save_map_binary(
        {
            "objects": [
                {
                    "id": 1,
                    "type": "vehicle",
                    "position": [{"x": float(t), "y": 0.0, "z": 0.0} for t in range(91)],
                    "velocity": [{"x": 1.0, "y": 0.0, "z": 0.0} for _ in range(91)],
                    "heading": [0.0] * 91,
                    "valid": [1] * 91,
                    "width": 2.0,
                    "length": 4.5,
                    "height": 1.5,
                    "goalPosition": {"x": 80.0, "y": 0.0, "z": 0.0},
                    "mark_as_expert": False,
                }
            ],
            "roads": [
                {
                    "id": 10,
                    "type": "lane",
                    "geometry": [{"x": float(k) * 5.0, "y": 0.0, "z": 0.0} for k in range(20)],
                    "exit_lanes": [],
                }
            ],
        },
        str(split_dir / "map_000000.bin"),
        0,
    )

    env = Drive(
        num_agents=1,
        num_maps=1,
        data_root=str(tmp_path),
        split="testing",
        action_type="continuous",
        dynamics_model="classic",
        control_mode="control_vehicles",
        goal_behavior=2,
        episode_length=20,
        init_steps=0,
    )
    try:
        shape = (1, 1, 5)

        def _valid_bufs():
            return (
                np.zeros(shape, dtype=np.float32),
                np.zeros(shape, dtype=np.float32),
                np.zeros(shape, dtype=np.float32),
                np.zeros(shape, dtype=np.float32),
                np.zeros(shape, dtype=np.int32),
            )

        def _call(bufs, sim_steps=5, num_rollouts=1, mv_mode=1, tv=15.0, seed=0):
            binding.vec_rollout_c_native(
                env.c_envs, sim_steps, num_rollouts, mv_mode, tv, 1.0, 1.5, 1.0, 2.0, seed, *bufs
            )

        # Bad scalar types / negative bounds
        with pytest.raises(TypeError):
            _call(_valid_bufs(), sim_steps="5")
        with pytest.raises(TypeError):
            _call(_valid_bufs(), tv="fast")
        with pytest.raises(ValueError):
            _call(_valid_bufs(), sim_steps=-1)
        with pytest.raises(ValueError):
            _call(_valid_bufs(), num_rollouts=-1)

        # Wrong dtypes (float64 for x/y/z/h, int64 for id)
        for bad_idx, bad_dtype in (
            (0, np.float64),
            (1, np.float64),
            (2, np.float64),
            (3, np.float64),
            (4, np.int64),
            (4, np.float32),
        ):
            bufs = list(_valid_bufs())
            bufs[bad_idx] = np.zeros(shape, dtype=bad_dtype)
            with pytest.raises(ValueError, match="dtype"):
                _call(tuple(bufs))

        # Non-3D and mismatched shapes on non-x buffers
        bufs_2d = list(_valid_bufs())
        bufs_2d[1] = np.zeros((1, 5), dtype=np.float32)
        with pytest.raises(ValueError, match="3D"):
            _call(tuple(bufs_2d))

        bufs_mismatch = list(_valid_bufs())
        bufs_mismatch[4] = np.zeros((1, 1, 4), dtype=np.int32)
        with pytest.raises(ValueError, match="shape"):
            _call(tuple(bufs_mismatch))

        # Non-contiguous and read-only buffers
        bufs_nc = list(_valid_bufs())
        bufs_nc[0] = np.asfortranarray(np.zeros((2, 2, 5), dtype=np.float32))[:1, :1, :]
        with pytest.raises(ValueError, match="contiguous"):
            _call(tuple(bufs_nc))

        bufs_ro = list(_valid_bufs())
        bufs_ro[2].setflags(write=False)
        with pytest.raises(ValueError, match="writeable"):
            _call(tuple(bufs_ro))

        # Valid call succeeds cleanly
        ok_bufs = _valid_bufs()
        _call(ok_bufs)
        assert np.all(np.isfinite(ok_bufs[0]))
    finally:
        env.close()


def test_wosac_duplicate_scenario_id_warning_no_mutation(caplog):
    """Verify _warn_duplicate_scenario_ids warns on colliding scenario_ids without mutating gt."""
    import logging

    from pufferlib.ocean.benchmark.eval_realism import _warn_duplicate_scenario_ids

    gt_dup = {"scenario_id": np.zeros((16, 1), dtype=np.int32)}
    gt_before = gt_dup["scenario_id"].copy()
    with caplog.at_level(logging.WARNING, logger="realism"):
        warned = _warn_duplicate_scenario_ids(gt_dup, num_envs=4)
    assert warned is True
    assert np.array_equal(gt_dup["scenario_id"], gt_before)
    assert "unique scenario_id" in caplog.text

    caplog.clear()
    gt_ok = {"scenario_id": np.array([[0], [0], [1], [1], [2], [3]], dtype=np.int32)}
    with caplog.at_level(logging.WARNING, logger="realism"):
        assert _warn_duplicate_scenario_ids(gt_ok, num_envs=4) is False
        assert _warn_duplicate_scenario_ids(gt_dup, num_envs=1) is False
    assert caplog.text == ""


def test_wosac_disambiguate_duplicate_scenario_ids_matches_single_map_eval(tmp_path: Path, monkeypatch):
    """Verify disambiguate_duplicate_scenario_ids separates colliding header scenario_id=0 maps identically to single-map eval."""
    from pufferlib.evaluation.config import ActionConfig
    from pufferlib.ocean.benchmark import eval_realism
    from pufferlib.ocean.benchmark.evaluator import WOSACEvaluator
    from pufferlib.ocean.drive.drive import Drive, save_map_binary

    def _make_map(shift_x: float, speed: float) -> dict:
        t = np.arange(91, dtype=np.float32) * 0.1
        return {
            "metadata": {
                "sdc_track_index": 0,
                "tracks_to_predict": [{"track_index": 0}, {"track_index": 1}],
            },
            "objects": [
                {
                    "id": 10,
                    "type": "vehicle",
                    "position": [{"x": float(shift_x + speed * ti), "y": 0.0, "z": 0.0} for ti in t],
                    "velocity": [{"x": float(speed), "y": 0.0, "z": 0.0} for _ in t],
                    "heading": [0.0] * 91,
                    "valid": [1] * 91,
                    "length": 4.5,
                    "width": 2.0,
                    "height": 1.5,
                    "goalPosition": {"x": float(shift_x + speed * 9.0), "y": 0.0, "z": 0.0},
                    "mark_as_expert": False,
                },
                {
                    "id": 20,
                    "type": "vehicle",
                    "position": [{"x": float(shift_x + 15.0 + speed * 0.9 * ti), "y": 3.5, "z": 0.0} for ti in t],
                    "velocity": [{"x": float(speed * 0.9), "y": 0.0, "z": 0.0} for _ in t],
                    "heading": [0.0] * 91,
                    "valid": [1] * 91,
                    "length": 4.5,
                    "width": 2.0,
                    "height": 1.5,
                    "goalPosition": {"x": float(shift_x + 15.0 + speed * 8.1), "y": 3.5, "z": 0.0},
                    "mark_as_expert": False,
                },
            ],
            "roads": [
                {
                    "id": 99,
                    "type": "lane",
                    "geometry": [{"x": float(shift_x + k * 5.0), "y": 0.0, "z": 0.0} for k in range(25)],
                    "exit_lanes": [],
                },
                {
                    "id": 100,
                    "type": "road_edge",
                    "geometry": [{"x": float(shift_x - 10.0), "y": -5.0, "z": 0.0}, {"x": float(shift_x + 120.0), "y": -5.0, "z": 0.0}],
                },
                {
                    "id": 101,
                    "type": "road_edge",
                    "geometry": [{"x": float(shift_x - 10.0), "y": 8.5, "z": 0.0}, {"x": float(shift_x + 120.0), "y": 8.5, "z": 0.0}],
                },
            ],
        }

    # 1. Colliding split: all 3 maps store unique_map_id = 0 (like upstream pufferinter / interactive1k)
    dup_dir = tmp_path / "pufferinter"
    dup_dir.mkdir(parents=True)
    # 2. Clean split: distinct unique_map_ids = 1000, 1001, 1002 (must remain untouched no-op)
    ok_dir = tmp_path / "pufferrandom"
    ok_dir.mkdir(parents=True)
    for idx, (sx, spd) in enumerate([(0.0, 5.0), (50.0, 7.0), (100.0, 4.0)]):
        mdata = _make_map(sx, spd)
        save_map_binary(mdata, str(dup_dir / f"map_{idx:06d}.bin"), unique_map_id=0, trajectory_length=91)
        save_map_binary(mdata, str(ok_dir / f"map_{idx:06d}.bin"), unique_map_id=1000 + idx, trajectory_length=91)

    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(tmp_path))
    realism_ini = os.path.join(eval_realism._CONFIG_DIR, "realism.ini")
    ev = WOSACEvaluator({"eval": {"wosac_init_steps": 10, "wosac_num_rollouts": 4, "num_workers": 1}, "train": {"device": "cpu"}})
    common_kw = dict(
        control_mode="control_wosac",
        init_mode="create_all_valid",
        init_steps=10,
        episode_length=91,
        action_type="continuous",
        goal_behavior=2,
        collision_behavior=0,
        offroad_behavior=0,
        max_controlled_agents=-1,
        ini_file=realism_ini,
    )

    # Reference: evaluate each colliding map individually
    single_scores = {}
    for mid in range(3):
        env_s = Drive(num_maps=1, num_agents=20, split="pufferinter", map_id=mid, use_all_maps=False, **common_kw)
        try:
            gt_s, sim_s, sv_s, st_s, re_s = eval_realism._evaluate_batch(env_s, "idm", {}, ActionConfig(), 4, 81, 91)
            df_s = eval_realism._compute_and_collect(ev, gt_s, sim_s, sv_s, st_s, re_s, 4)
            single_scores[mid] = df_s.iloc[0]
        finally:
            env_s.close()

    # Batched colliding split WITH disambiguation -> must match per-map single evaluation identically
    env_b = Drive(num_maps=3, num_agents=60, split="pufferinter", use_all_maps=True, **common_kw)
    try:
        gt_b, sim_b, sv_b, st_b, re_b = eval_realism._evaluate_batch(env_b, "idm", {}, ActionConfig(), 4, 81, 91)
        assert sorted(set(gt_b["scenario_id"].reshape(-1).tolist())) == [0]
        changed = eval_realism.disambiguate_duplicate_scenario_ids(env_b, gt_b, re_b)
        assert changed is True
        assert sorted(set(gt_b["scenario_id"].reshape(-1).tolist())) == [0, 1, 2]
        assert sorted(set(re_b["scenario_id"].reshape(-1).tolist())) == [0, 1, 2]
        df_b = eval_realism._compute_and_collect(ev, gt_b, sim_b, sv_b, st_b, re_b, 4)
        assert len(df_b) == 3
        for mid in range(3):
            for col in ("realism_meta_score", "ade", "min_ade", "likelihood_distance_to_road_edge", "likelihood_distance_to_nearest_object"):
                assert abs(float(df_b.loc[mid, col]) - float(single_scores[mid][col])) < 1e-6
    finally:
        env_b.close()

    # Clean distinct-ID split -> strict no-op, preserves original IDs [1000, 1001, 1002]
    env_ok = Drive(num_maps=3, num_agents=60, split="pufferrandom", use_all_maps=True, **common_kw)
    try:
        gt_ok, _, _, _, re_ok = eval_realism._evaluate_batch(env_ok, "idm", {}, ActionConfig(), 2, 81, 91)
        gt_before = gt_ok["scenario_id"].copy()
        re_before = re_ok["scenario_id"].copy()
        assert eval_realism.disambiguate_duplicate_scenario_ids(env_ok, gt_ok, re_ok) is False
        assert np.array_equal(gt_ok["scenario_id"], gt_before)
        assert np.array_equal(re_ok["scenario_id"], re_before)
    finally:
        env_ok.close()


def test_eval_realism_ppo_family_refactor_bit_exact(tmp_path: Path):
    """Verify deduplicated _run_ppo_family_rollouts matches inline discrete PPO stepping bit-for-bit."""
    import pufferlib.pytorch
    from pufferlib.evaluation.config import ActionConfig
    from pufferlib.models import LSTMWrapper
    from pufferlib.ocean.benchmark.eval_realism import _evaluate_batch
    from pufferlib.ocean.drive.drive import Drive, save_map_binary
    from pufferlib.ocean.torch import Drive as DrivePolicy
    from pufferlib.ocean.torch import DriveConditioned as DriveConditionedPolicy
    from pufferlib.ocean.torch import DriveNoGoal as DriveNoGoalPolicy
    from pufferlib.planning.policy import _make_drive_space_proxy

    split_dir = tmp_path / "validation"
    split_dir.mkdir(parents=True)
    save_map_binary(
        {
            "objects": [
                {
                    "id": 1,
                    "type": "vehicle",
                    "position": [{"x": float(t), "y": 0.0, "z": 0.0} for t in range(91)],
                    "velocity": [{"x": 1.0, "y": 0.0, "z": 0.0} for _ in range(91)],
                    "heading": [0.0] * 91,
                    "valid": [1] * 91,
                    "width": 2.0,
                    "length": 4.5,
                    "height": 1.5,
                    "goalPosition": {"x": 80.0, "y": 0.0, "z": 0.0},
                    "mark_as_expert": False,
                }
            ],
            "roads": [
                {
                    "id": 10,
                    "type": "lane",
                    "geometry": [{"x": float(k) * 5.0, "y": 0.0, "z": 0.0} for k in range(20)],
                    "exit_lanes": [],
                }
            ],
        },
        str(split_dir / "map_000000.bin"),
        0,
    )

    ac = ActionConfig()
    accel_vals = np.array([-4.0, -2.67, -1.33, 0.0, 1.33, 2.67, 4.0], dtype=np.float32)
    accel_norm = accel_vals / np.max(np.abs(accel_vals))
    steer_vals = np.linspace(-1.0, 1.0, 13, dtype=np.float32)
    num_steer = len(steer_vals)

    for planner_type, policy_cls, reward_cond in (
        ("ppo", DrivePolicy, False),
        ("conditioned", DriveConditionedPolicy, True),
        ("ppo_nogoal", DriveNoGoalPolicy, False),
    ):
        env_kwargs = {
            "num_agents": 1,
            "num_maps": 1,
            "use_all_maps": True,
            "data_root": str(tmp_path),
            "split": "validation",
            "action_type": "continuous",
            "dynamics_model": "classic",
            "control_mode": "control_wosac",
            "goal_behavior": 2,
            "episode_length": 91,
            "init_steps": 10,
            "reward_conditioning": reward_cond,
        }
        if reward_cond:
            env_kwargs["creward_deterministic"] = True
            env_kwargs["creward_traffic"] = [(0.0,) * 9]
        env = Drive(**env_kwargs)
        try:
            torch.manual_seed(123)
            proxy = _make_drive_space_proxy(
                env, action_type="discrete", **({"reward_conditioning": True} if reward_cond else {})
            )
            init_policy = LSTMWrapper(proxy, policy_cls(proxy, input_size=64, hidden_size=256), 256, 256).eval()
            ckpt_path = tmp_path / f"{planner_type}.pt"
            torch.save({"model_state_dict": init_policy.state_dict()}, ckpt_path)

            torch.manual_seed(777)
            _, sim_fast, valid_fast, _, _ = _evaluate_batch(
                env,
                planner_type,
                {"weights_path": str(ckpt_path), "device": "cpu", "temperature": 0.9},
                ac,
                num_rollouts=2,
                sim_steps=6,
                episode_length=91,
            )

            # Inline reference rollout reproducing exact pre-refactor construction + sampling RNG order
            torch.manual_seed(777)
            env.reset()
            na = env.num_agents
            ref_proxy = _make_drive_space_proxy(
                env, action_type="discrete", **({"reward_conditioning": True} if reward_cond else {})
            )
            ref_policy = LSTMWrapper(
                ref_proxy, policy_cls(ref_proxy, input_size=64, hidden_size=256), 256, 256
            ).eval()
            ref_policy.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=False)["model_state_dict"])
            ref_x = np.zeros((na, 2, 6), dtype=np.float32)
            ref_y = np.zeros((na, 2, 6), dtype=np.float32)
            ref_h = np.zeros((na, 2, 6), dtype=np.float32)
            for r in range(2):
                obs, _ = env.reset()
                state = {"lstm_h": torch.zeros(na, 256), "lstm_c": torch.zeros(na, 256)}
                for s in range(6):
                    st = env.get_global_agent_state()
                    ref_x[:, r, s] = st["x"][:na]
                    ref_y[:, r, s] = st["y"][:na]
                    ref_h[:, r, s] = st["heading"][:na]
                    with torch.no_grad():
                        logits, _ = ref_policy.forward_eval(torch.as_tensor(obs[:na]).float(), state)
                        if isinstance(logits, torch.Tensor):
                            logits = logits / 0.9
                        elif isinstance(logits, (list, tuple)):
                            logits = [head / 0.9 for head in logits]
                        action, _, _ = pufferlib.pytorch.sample_logits(logits)
                    fi = action.cpu().numpy().flatten()
                    act = np.stack([accel_norm[fi // num_steer], steer_vals[fi % num_steer]], axis=-1).astype(np.float32)
                    obs, _, _, _, _ = env.step(act)

            assert np.array_equal(sim_fast["x"], ref_x)
            assert np.array_equal(sim_fast["y"], ref_y)
            assert np.array_equal(sim_fast["heading"], ref_h)
            assert valid_fast.shape == (na, 2, 6)
        finally:
            env.close()


def test_ground_truth_trajectories_short_episode_no_overflow(tmp_path: Path):
    """Verify get_ground_truth_trajectories clamps to output buffer num_timesteps without heap corruption."""
    import gc

    from pufferlib.ocean.drive import binding
    from pufferlib.ocean.drive.drive import Drive, save_map_binary

    split_dir = tmp_path / "validation"
    split_dir.mkdir(parents=True)
    save_map_binary(
        {
            "objects": [
                {
                    "id": 1,
                    "type": "vehicle",
                    "position": [{"x": float(t) * 2.0, "y": 1.0, "z": 0.0} for t in range(91)],
                    "velocity": [{"x": 2.0, "y": 0.0, "z": 0.0} for _ in range(91)],
                    "heading": [0.0] * 91,
                    "valid": [1] * 91,
                    "width": 2.0,
                    "length": 4.5,
                    "height": 1.5,
                    "goalPosition": {"x": 180.0, "y": 1.0, "z": 0.0},
                    "mark_as_expert": False,
                }
            ],
            "roads": [
                {
                    "id": 10,
                    "type": "lane",
                    "geometry": [{"x": float(k) * 5.0, "y": 1.0, "z": 0.0} for k in range(20)],
                    "exit_lanes": [],
                }
            ],
        },
        str(split_dir / "map_000000.bin"),
        0,
    )

    # episode_length=20 < array_size=91 previously overflowed the 15-step NumPy buffer and crashed gc.collect()
    env = Drive(
        num_agents=1,
        num_maps=1,
        use_all_maps=True,
        data_root=str(tmp_path),
        split="validation",
        action_type="continuous",
        dynamics_model="classic",
        control_mode="control_wosac",
        goal_behavior=2,
        episode_length=20,
        init_steps=5,
    )
    try:
        env.reset()
        gt = env.get_ground_truth_trajectories()
        assert gt["x"].shape == (1, 1, 15)
        expected_x = np.arange(5, 20, dtype=np.float32) * 2.0
        np.testing.assert_allclose(gt["x"][0, 0], expected_x, atol=1e-4)

        # Invalid dtype / shape must raise ValueError cleanly
        with pytest.raises(ValueError):
            binding.vec_get_global_ground_truth_trajectories(
                env.c_envs,
                np.zeros((1, 15), dtype=np.float64),
                np.zeros((1, 15), dtype=np.float32),
                np.zeros((1, 15), dtype=np.float32),
                np.zeros((1, 15), dtype=np.float32),
                np.zeros((1, 15), dtype=np.int32),
                np.zeros(1, dtype=np.int32),
                np.zeros(1, dtype=np.int32),
                np.zeros(1, dtype=np.int32),
            )
    finally:
        env.close()
    gc.collect()


def test_drive_accepts_interactive1k_and_random1k_splits(tmp_path: Path):
    """Verify Drive accepts interactive1k and random1k splits alongside legacy pufferinter/pufferrandom."""
    from pufferlib.ocean.drive.drive import Drive, save_map_binary

    sample_map = {
        "objects": [
            {
                "id": 1,
                "type": "vehicle",
                "position": [{"x": float(t), "y": 0.0, "z": 0.0} for t in range(91)],
                "velocity": [{"x": 1.0, "y": 0.0, "z": 0.0} for _ in range(91)],
                "heading": [0.0] * 91,
                "valid": [1] * 91,
                "width": 2.0,
                "length": 4.5,
                "height": 1.5,
                "goalPosition": {"x": 80.0, "y": 0.0, "z": 0.0},
                "mark_as_expert": False,
            }
        ],
        "roads": [
            {
                "id": 10,
                "type": "lane",
                "geometry": [{"x": float(k) * 5.0, "y": 0.0, "z": 0.0} for k in range(20)],
                "exit_lanes": [],
            }
        ],
    }
    for split in ("interactive1k", "random1k", "pufferinter", "pufferrandom"):
        split_dir = tmp_path / split
        split_dir.mkdir(parents=True, exist_ok=True)
        save_map_binary(sample_map, str(split_dir / "map_000000.bin"), 0)
        env = Drive(
            num_agents=1,
            num_maps=1,
            use_all_maps=True,
            data_root=str(tmp_path),
            split=split,
            action_type="continuous",
            dynamics_model="classic",
            control_mode="control_vehicles",
            goal_behavior=2,
            episode_length=20,
            init_steps=0,
        )
        try:
            obs, _ = env.reset(seed=0)
            assert obs.shape[0] == 1
            obs2, _, _, _, _ = env.step(np.zeros((1, 2), dtype=np.float32))
            assert np.all(np.isfinite(obs2))
        finally:
            env.close()

    with pytest.raises(AssertionError, match="Passed parameter 'split'"):
        Drive(num_agents=1, num_maps=1, data_root=str(tmp_path), split="nonexistent_split")


def test_shared_with_assets_and_joint_space_parity(tmp_path: Path):
    """Verify binding.shared_with_assets matches binding.shared and uniform joint_space is exact."""
    import gymnasium

    from pufferlib.ocean.drive.drive import Drive
    from pufferlib.spaces import joint_space

    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True, exist_ok=True)
    _write_synthetic_pdm_map(split_dir / "map_000000.bin")

    kw = dict(
        num_agents=3,
        num_maps=1,
        split="testing",
        data_root=str(tmp_path),
        init_mode=0,
        control_mode=0,
        init_steps=0,
        max_controlled_agents=-1,
        goal_behavior=2,
        goal_target_distance=20.0,
        goal_lane_change_prob=0.0,
        use_all_maps=1,
        map_id=-1,
    )
    off1, mids1, n1 = binding.shared(**kw)
    off2, mids2, n2, cap = binding.shared_with_assets(**kw)
    assert off1 == off2 and mids1 == mids2 and n1 == n2 == 1
    assert cap is not None
    del cap

    env = Drive(
        num_agents=3,
        num_maps=1,
        use_all_maps=True,
        data_root=str(tmp_path),
        split="testing",
        action_type="continuous",
        dynamics_model="classic",
        control_mode="control_vehicles",
        goal_behavior=2,
        episode_length=30,
        init_steps=0,
    )
    try:
        obs, _ = env.reset(seed=0)
        assert obs.shape[0] == 3
    finally:
        env.close()

    # Uniform Box & single-dim MultiDiscrete joint_space parity
    box_u = gymnasium.spaces.Box(low=-np.inf, high=np.inf, shape=(16,), dtype=np.float32)
    jb_u = joint_space(box_u, 10)
    assert jb_u.shape == (10, 16) and jb_u.dtype == np.float32
    assert np.array_equal(jb_u.low, np.full((10, 16), -np.inf, dtype=np.float32))
    assert np.array_equal(jb_u.high, np.full((10, 16), np.inf, dtype=np.float32))
    assert not np.any(jb_u.bounded_below) and not np.any(jb_u.bounded_above)

    md1 = gymnasium.spaces.MultiDiscrete([91])
    jmd1 = joint_space(md1, 5)
    assert jmd1.shape == (5, 1) and np.all(jmd1.low == 0) and np.all(jmd1.high == 90)


def test_vec_rollout_pdm_shared_background_edge_cases(tmp_path: Path):
    """Verify shared-background vec_rollout_pdm is bit-exact vs N=1 full c_step across cb/tm/gb and c_reset."""
    from pufferlib.ocean.drive.batch_env import DriveBatch
    from pufferlib.ocean.drive.drive import Drive

    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True, exist_ok=True)
    _write_synthetic_pdm_map(split_dir / "map_000000.bin")

    N, H = 6, 40
    vels = np.array([5.0, 15.0, 25.0, 5.0, 15.0, 25.0], dtype=np.float32)
    offs = np.array([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype=np.float32)

    for cb in (0, 2):
        for tm in (0, 1):
            for gb in (2, 3, 4):
                env = Drive(
                    num_agents=3,
                    num_maps=1,
                    use_all_maps=True,
                    data_root=str(tmp_path),
                    split="testing",
                    action_type="continuous",
                    dynamics_model="classic",
                    control_mode="control_vehicles",
                    goal_behavior=gb,
                    collision_behavior=cb,
                    offroad_behavior=2,
                    termination_mode=tm,
                    episode_length=60,
                    init_steps=0,
                )
                batch_n = DriveBatch.from_env(env, N, ego_agent_idx=0)
                batches_1 = [DriveBatch.from_env(env, 1, ego_agent_idx=0) for _ in range(N)]
                try:
                    env.reset(seed=0)
                    for step_target in (0, 35):  # 35 + 40 > 60 exercises mid-horizon c_reset!
                        while env.tick < step_target:
                            env.step(np.zeros((env.num_agents, 2), dtype=np.float32))
                        snap = env.create_snapshot()
                        try:
                            arrs_n = [np.zeros(N, dtype=np.float32) for _ in range(7)]
                            tr_n = np.zeros((N, H + 1, 2), dtype=np.float32)
                            binding.vec_rollout_pdm(
                                batch_n.c_envs, snap[0], 0, vels, offs, 0, H, 0.2222, 1, *arrs_n, tr_n
                            )
                            for p in range(N):
                                arrs_1 = [np.zeros(1, dtype=np.float32) for _ in range(7)]
                                tr_1 = np.zeros((1, H + 1, 2), dtype=np.float32)
                                binding.vec_rollout_pdm(
                                    batches_1[p].c_envs,
                                    snap[0],
                                    0,
                                    vels[p : p + 1],
                                    offs[p : p + 1],
                                    0,
                                    H,
                                    0.2222,
                                    1,
                                    *arrs_1,
                                    tr_1,
                                )
                                for k in range(7):
                                    assert arrs_n[k][p] == arrs_1[k][0]
                                assert np.array_equal(tr_n[p], tr_1[0])
                        finally:
                            env.free_snapshot(snap)
                finally:
                    batch_n.close()
                    for b in batches_1:
                        b.close()
                    env.close()


def test_vec_rollout_c_native_deterministic_dedup(tmp_path: Path):
    """Verify deterministic vec_rollout_c_native multi-rollout dedup matches R=1 bit-for-bit."""
    from pufferlib.ocean.drive.drive import Drive

    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True, exist_ok=True)
    _write_synthetic_pdm_map(split_dir / "map_000000.bin")

    env = Drive(
        num_agents=3,
        num_maps=1,
        use_all_maps=True,
        data_root=str(tmp_path),
        split="testing",
        action_type="continuous",
        dynamics_model="classic",
        control_mode="control_vehicles",
        goal_behavior=3,
        collision_behavior=2,
        offroad_behavior=2,
        termination_mode=1,
        episode_length=60,
        init_steps=0,
    )
    try:
        n = env.num_agents
        out4 = [np.empty((n, 4, 30), dtype=np.float32) for _ in range(4)] + [np.empty((n, 4, 30), dtype=np.int32)]
        out1 = [np.empty((n, 1, 30), dtype=np.float32) for _ in range(4)] + [np.empty((n, 1, 30), dtype=np.int32)]
        binding.vec_rollout_c_native(env.c_envs, 30, 4, 1, 15.0, 1.0, 1.5, 1.0, 3.0, 0, *out4)
        binding.vec_rollout_c_native(env.c_envs, 30, 1, 1, 15.0, 1.0, 1.5, 1.0, 3.0, 0, *out1)
        for k in range(5):
            for r in range(4):
                assert np.array_equal(out4[k][:, r, :], out1[k][:, 0, :])
    finally:
        env.close()


def test_smart_cpu_kd_simd_and_binary_reader_ops(tmp_path: Path):
    """Verify exact parity, mutation safety, and input validation of Round 7 SMART CPU C++ ops."""
    import math

    import pufferlib._C  # noqa: F401
    from pufferlib.prediction.binary_reader import read_binary_scenario
    from pufferlib.prediction.dataset import WaymoBinaryDataset
    from pufferlib.prediction.map_tokenizer import load_map_codebook
    from pufferlib.prediction.trajectory_tokenizer import load_motion_codebook, match_tokens

    rng = np.random.default_rng(2026)

    # 1. Map 6D KD-tree: exact match vs float64 brute force + codebook mutation safety + K <= 32
    map_cb = load_map_codebook()
    sf = map_cb["_sample_flat_f64_t"].clone()
    ssq = map_cb["_sample_sq_f64_t"].clone()
    q_map = torch.from_numpy(rng.normal(scale=2.0, size=(256, 6)).astype(np.float64))
    got_map = torch.ops.pufferlib.match_map_tokens_cpu(q_map, sf, ssq).numpy()
    bf_scores = ssq.numpy()[None, :] - 2.0 * (q_map.numpy() @ sf.numpy().T)
    exp_map = np.argmin(bf_scores, axis=1)
    assert np.array_equal(got_map, exp_map)

    # Mutate copy in-place: hash-keyed KD cache must rebuild and stay exact
    sf_mut = sf.clone()
    sf_mut[17] = q_map[0]
    ssq_mut = (sf_mut * sf_mut).sum(dim=1)
    got_mut = torch.ops.pufferlib.match_map_tokens_cpu(q_map[:8], sf_mut, ssq_mut).numpy()
    bf_mut = ssq_mut.numpy()[None, :] - 2.0 * (q_map[:8].numpy() @ sf_mut.numpy().T)
    assert np.array_equal(got_mut, np.argmin(bf_mut, axis=1))
    assert got_mut[0] == 17

    # Small K <= 32 path
    sf_small = sf[:16].contiguous()
    ssq_small = ssq[:16].contiguous()
    got_small = torch.ops.pufferlib.match_map_tokens_cpu(q_map[:32], sf_small, ssq_small).numpy()
    bf_small = ssq_small.numpy()[None, :] - 2.0 * (q_map[:32].numpy() @ sf_small.numpy().T)
    assert np.array_equal(got_small, np.argmin(bf_small, axis=1))

    # 2. Motion 2D KD-tree + SIMD bailout (veh tight + ped/cyc size-mismatched dense shell)
    mcb_all = load_motion_codebook()["token"]
    for key in ("veh", "ped", "cyc"):
        cb_np = np.array(mcb_all[key], dtype=np.float64, copy=True)
        cb_sum_np = np.ascontiguousarray(cb_np.sum(axis=1), dtype=np.float64)
        pos = rng.normal(scale=20.0, size=(24, 21, 2)).astype(np.float32)
        head = rng.uniform(-math.pi, math.pi, size=(24, 21)).astype(np.float32)
        valid = rng.random(size=(24, 21)) > 0.15
        tok_idx, tok_con = match_tokens(pos, head, valid, mcb_all[key], shift=5)
        assert tok_idx.shape == (24, 4) and tok_con.shape == (24, 4, 4, 2)

        q_local = rng.normal(scale=3.0, size=(64, 4, 2)).astype(np.float64)
        got_step = torch.ops.pufferlib.match_tokens_step_cpu(
            torch.from_numpy(q_local), torch.from_numpy(cb_np), torch.from_numpy(cb_sum_np)
        ).numpy()
        bf_d = np.sqrt(((q_local[:, None, :, :] - cb_np[None, :, :, :]) ** 2).sum(axis=-1)).sum(axis=-1)
        assert np.array_equal(got_step, np.argmin(bf_d, axis=1))

    # Codebook mutation safety on match_tokens_step_cpu
    cb_m = np.array(mcb_all["veh"][:64], dtype=np.float64, copy=True)
    cb_m_sum = np.ascontiguousarray(cb_m.sum(axis=1), dtype=np.float64)
    q1 = cb_m[5:6] + 1e-4
    assert (
        int(
            torch.ops.pufferlib.match_tokens_step_cpu(
                torch.from_numpy(q1), torch.from_numpy(cb_m), torch.from_numpy(cb_m_sum)
            ).item()
        )
        == 5
    )
    cb_m[42] = q1[0]
    cb_m_sum[42] = cb_m[42].sum(axis=0)
    assert (
        int(
            torch.ops.pufferlib.match_tokens_step_cpu(
                torch.from_numpy(q1), torch.from_numpy(cb_m), torch.from_numpy(cb_m_sum)
            ).item()
        )
        == 42
    )

    # Invalid-input TORCH_CHECK on prepare_motion_codebook_cpu / clean_agent_trajectories_cpu
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.prepare_motion_codebook_cpu(
            torch.zeros((0, 4, 2), dtype=torch.float64), torch.zeros((0, 2), dtype=torch.float64)
        )
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.clean_agent_trajectories_cpu(
            torch.zeros((2, 10, 3), dtype=torch.float32),
            torch.zeros((2, 10), dtype=torch.float32),
            torch.zeros((2, 10, 2), dtype=torch.float32),
            torch.ones((2, 10), dtype=torch.bool),
            torch.zeros((2,), dtype=torch.float32),
        )

    # 3. clean_agent_trajectories_cpu exact parity (including invalid frame immediately after a cleaned jump)
    pos_c = torch.zeros((3, 8, 2), dtype=torch.float32)
    head_c = torch.tensor(
        [
            [0.0, 0.1, 0.2, 2.5, 9.9, 0.25, 0.3, 0.35],
            [0.0, 0.0, 0.5, 0.6, 0.0, 0.0, 0.7, 0.0],
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        ],
        dtype=torch.float32,
    )
    vel_c = torch.arange(3 * 8 * 2, dtype=torch.float32).reshape(3, 8, 2)
    val_c = torch.tensor(
        [
            [True, True, True, True, False, True, True, True],
            [False, False, True, True, False, False, True, False],
            [False] * 8,
        ],
        dtype=torch.bool,
    )
    center = torch.tensor([12.5, -3.25], dtype=torch.float32)
    torch.ops.pufferlib.clean_agent_trajectories_cpu(pos_c, head_c, vel_c, val_c, center)
    assert math.isclose(float(head_c[0, 3]), 0.2, abs_tol=1e-6)
    assert math.isclose(float(head_c[0, 4]), 2.5, abs_tol=1e-6)
    assert math.isclose(float(head_c[0, 5]), 0.25, abs_tol=1e-6)
    assert math.isclose(float(head_c[1, 0]), 0.5, abs_tol=1e-6)
    assert math.isclose(float(head_c[1, 4]), 0.6, abs_tol=1e-6)
    assert math.isclose(float(head_c[1, 7]), 0.7, abs_tol=1e-6)
    assert torch.allclose(pos_c[2], center.unsqueeze(0).expand(8, 2))

    # 4. read_binary_scenario_tensors_cpu exact parity vs Python read_binary_scenario + truncated check
    split_dir = tmp_path / "validation"
    split_dir.mkdir(parents=True, exist_ok=True)
    bin_path = split_dir / "map_000000.bin"
    _write_synthetic_pdm_map(bin_path)
    ds = WaymoBinaryDataset(data_dir=str(tmp_path), split="validation", max_files=1)
    fast_item = ds[0]
    slow_item = ds._process_scenario(read_binary_scenario(str(bin_path)))
    assert torch.equal(fast_item["agent"]["token_idx"], slow_item["agent"]["token_idx"])
    assert torch.equal(fast_item["pt_token"]["token_idx"], slow_item["pt_token"]["token_idx"])
    assert torch.equal(fast_item["agent"]["position"], slow_item["agent"]["position"])
    assert torch.equal(fast_item["pt_token"]["position"], slow_item["pt_token"]["position"])

    trunc_path = tmp_path / "trunc.bin"
    trunc_path.write_bytes(bin_path.read_bytes()[:12])
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.read_binary_scenario_tensors_cpu(str(trunc_path), 91)


def test_wosac_segment_bvh_and_deterministic_dedup(tmp_path: Path):
    """Verify exact parity and bounds checks of C++ 2D Segment BVH and deterministic WOSAC dedup."""
    import pufferlib._C  # noqa: F401
    from pufferlib.ocean.benchmark import estimators, map_metric_features, metrics
    from pufferlib.ocean.benchmark.evaluator import WOSACEvaluator

    rng = np.random.default_rng(77)

    # 1. C++ 2D Segment BVH vs dense PyTorch (cyclic + open + zero-length + NaN points)
    poly1 = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]], dtype=np.float32)
    poly2 = np.array([[20.0, -5.0], [20.0, -5.0], [25.0, 5.0], [30.0, 2.0]], dtype=np.float32)
    px = torch.from_numpy(np.concatenate([poly1[:, 0], poly2[:, 0]]))
    py = torch.from_numpy(np.concatenate([poly1[:, 1], poly2[:, 1]]))
    plens = torch.tensor([len(poly1), len(poly2)], dtype=torch.int64)
    segs = map_metric_features.prepare_road_edge_segments(px, py, plens)

    pts_np = rng.uniform(-5.0, 35.0, size=(256, 2)).astype(np.float32)
    pts_np[7] = [np.nan, 1.0]
    pts = torch.from_numpy(pts_np)
    got_bvh = torch.ops.pufferlib.signed_distance_to_segments_cpu(
        pts,
        segs["xy_starts"],
        segs["start_to_end"],
        segs["dot_se_se"],
        segs["prior_idx"],
        segs["next_idx"],
        segs["is_prior_valid"],
        segs["is_next_valid"],
        segs["is_convex_before"],
        segs["is_convex_after"],
    )
    # Reference via float64 dense formula (bypasses CPU float32 BVH dispatch)
    segs_f64 = {k: (v.double() if isinstance(v, torch.Tensor) and v.is_floating_point() else v) for k, v in segs.items()}
    ref_dense = map_metric_features._compute_signed_distance_to_flat_segments(pts.double(), segs_f64).float()
    assert torch.isnan(got_bvh[7])
    fin = torch.isfinite(ref_dense)
    assert float((got_bvh[fin] - ref_dense[fin]).abs().max().item()) < 2e-5
    assert int(((got_bvh[fin] > 0.0) != (ref_dense[fin] > 0.0)).sum().item()) == 0

    # Out-of-bounds prior_idx must trigger TORCH_CHECK
    bad_prior = segs["prior_idx"].clone()
    bad_prior[0] = 999
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.signed_distance_to_segments_cpu(
            pts[:4],
            segs["xy_starts"],
            segs["start_to_end"],
            segs["dot_se_se"],
            bad_prior,
            segs["next_idx"],
            segs["is_prior_valid"],
            segs["is_next_valid"],
            segs["is_convex_before"],
            segs["is_convex_after"],
        )

    # 2. Estimators zero-stride broadcast fast-path parity (including NaNs)
    lv = rng.normal(size=(16, 1, 20)).astype(np.float32)
    sv1 = rng.normal(size=(16, 1, 20)).astype(np.float32)
    sv1[3, 0, 5] = np.nan
    sv_bc = np.broadcast_to(sv1, (16, 16, 20))
    sv_full = np.repeat(sv1, 16, axis=1)
    for indep in (True, False):
        ll_bc = estimators.log_likelihood_estimate_timeseries(
            lv, sv_bc, -4.0, 4.0, 40, 0.1, treat_timesteps_independently=indep
        )
        ll_full = estimators.log_likelihood_estimate_timeseries(
            lv, sv_full, -4.0, 4.0, 40, 0.1, treat_timesteps_independently=indep
        )
        np.testing.assert_allclose(ll_bc, ll_full, atol=1e-12, rtol=1e-12, equal_nan=True)

    # 3. WOSACEvaluator deterministic dedup + shared road-edge segments parity
    n_ag, n_steps, n_roll = 6, 25, 8
    t_ax = np.arange(n_steps, dtype=np.float32)[None, None, :] * 0.5
    gt = {
        "x": np.broadcast_to(t_ax + np.arange(n_ag, dtype=np.float32)[:, None, None] * 6.0, (n_ag, 1, n_steps)).copy(),
        "y": np.broadcast_to(np.array([2.0, 6.0, 4.0, 2.0, 6.0, 4.0], dtype=np.float32)[:, None, None], (n_ag, 1, n_steps)).copy(),
        "z": np.zeros((n_ag, 1, n_steps), dtype=np.float32),
        "heading": np.zeros((n_ag, 1, n_steps), dtype=np.float32),
        "id": np.arange(n_ag, dtype=np.int32)[:, None],
        "scenario_id": np.array([[10], [10], [10], [20], [20], [20]], dtype=np.int32),
        "valid": np.ones((n_ag, 1, n_steps), dtype=bool),
    }
    sim1_x = gt["x"] + 0.15
    sim1_y = gt["y"] + 0.05
    sim = {
        "x": np.repeat(sim1_x, n_roll, axis=1),
        "y": np.repeat(sim1_y, n_roll, axis=1),
        "z": np.zeros((n_ag, n_roll, n_steps), dtype=np.float32),
        "heading": np.zeros((n_ag, n_roll, n_steps), dtype=np.float32),
        "id": np.repeat(gt["id"][..., None], n_roll, axis=1).repeat(n_steps, axis=2),
    }
    agent_state = {"length": np.full(n_ag, 4.5, dtype=np.float32), "width": np.full(n_ag, 2.0, dtype=np.float32)}
    road_edges = {
        "x": np.concatenate([poly1[:, 0], poly1[:, 0]]),
        "y": np.concatenate([poly1[:, 1], poly1[:, 1]]),
        "lengths": np.array([len(poly1), len(poly1)], dtype=np.int64),
        "scenario_id": np.array([10, 20], dtype=np.int32),
    }
    ev = WOSACEvaluator({"eval": {"wosac_init_steps": 0, "wosac_num_rollouts": n_roll}, "train": {"device": "cpu"}})
    df_dedup = ev.compute_metrics(gt, sim, agent_state, road_edges, aggregate_results=False)
    # Perturb by 0 on an extra path? Compare against stochastic-branch by perturbing 1e-7 on one step of one rollout?
    # Even cleaner: verify R=1 map/interaction features directly match R=8 non-dedup metrics.compute_*
    d_full, off_full = metrics.compute_map_features(
        sim["x"], sim["y"], sim["heading"], gt["scenario_id"], agent_state["length"], agent_state["width"], road_edges, device=torch.device("cpu")
    )
    pre_segs: dict = {}
    d_1, off_1 = metrics.compute_map_features(
        sim["x"][:, :1, :], sim["y"][:, :1, :], sim["heading"][:, :1, :], gt["scenario_id"], agent_state["length"], agent_state["width"], road_edges, device=torch.device("cpu"), precomputed_segs=pre_segs
    )
    assert set(pre_segs.keys()) == {10, 20}
    np.testing.assert_array_equal(d_full, np.repeat(d_1, n_roll, axis=1))
    np.testing.assert_array_equal(off_full, np.repeat(off_1, n_roll, axis=1))
    assert np.all(np.isfinite(df_dedup["realism_meta_score"].values))


def test_vec_rollout_pdm_shared_bg_abort_and_stopped_ego_regressions(tmp_path: Path):
    """Regression tests for vec_rollout_pdm shared-bg edge cases:
    1) 1-agent map with termination_mode=1 (e0 restoration & init_gd),
    2) 2-agent map where non-ego dies mid-horizon aborting shared-bg pass (e0_dirty restore),
    3) stopped ego hit by background vehicle triggering c_reset (offroad_behavior=1, collision_behavior=1, tm=1),
    4) 4-agent multi-vehicle collision killing all remaining agents under termination_mode=1.
    """
    import math

    from pufferlib.ocean.drive.batch_env import DriveBatch
    from pufferlib.ocean.drive.drive import Drive, save_map_binary

    def _road_strip(y_lo: float = -3.0, y_hi: float = 3.0):
        return [
            {
                "id": 100,
                "type": "lane",
                "map_element_id": 2,
                "geometry": [{"x": float(k) * 5.0, "y": 0.0, "z": 0.0} for k in range(25)],
                "exit_lanes": [],
            },
            {
                "id": 101,
                "type": "road_edge",
                "map_element_id": 15,
                "geometry": [{"x": float(k) * 5.0, "y": y_lo, "z": 0.0} for k in range(25)],
                "exit_lanes": [],
            },
            {
                "id": 102,
                "type": "road_edge",
                "map_element_id": 15,
                "geometry": [{"x": float(k) * 5.0, "y": y_hi, "z": 0.0} for k in range(25)],
                "exit_lanes": [],
            },
        ]

    def _veh(oid: int, x0: float, y0: float, vx: float, vy: float, hd: float, gx: float, gy: float, t_len: int = 91):
        return {
            "id": oid,
            "type": "vehicle",
            "position": [{"x": x0 + vx * 0.1 * t, "y": y0 + vy * 0.1 * t, "z": 0.0} for t in range(t_len)],
            "velocity": [{"x": vx, "y": vy, "z": 0.0} for _ in range(t_len)],
            "heading": [hd] * t_len,
            "valid": [1] * t_len,
            "width": 2.0,
            "length": 4.5,
            "height": 1.5,
            "goalPosition": {"x": gx, "y": gy, "z": 0.0},
            "mark_as_expert": False,
        }

    def _assert_n_matches_single(case_dir: Path, objects: list[dict], cb: int, ob: int, gb: int, tm: int, roads=None):
        split_dir = case_dir / "testing"
        split_dir.mkdir(parents=True, exist_ok=True)
        save_map_binary({"objects": objects, "roads": roads or _road_strip()}, str(split_dir / "map_000000.bin"), 0)

        n_prop, horizon = 4, 40
        vels = np.array([5.0, 12.0, 20.0, 25.0], dtype=np.float32)
        offs = np.array([-1.0, 0.0, 1.0, -1.0], dtype=np.float32)

        env = Drive(
            num_agents=max(len(objects), 4),
            num_maps=1,
            use_all_maps=True,
            data_root=str(case_dir),
            split="testing",
            action_type="continuous",
            dynamics_model="classic",
            control_mode="control_vehicles",
            goal_behavior=gb,
            collision_behavior=cb,
            offroad_behavior=ob,
            termination_mode=tm,
            episode_length=91,
            init_steps=0,
        )
        batch_n = DriveBatch.from_env(env, n_prop, ego_agent_idx=0)
        batches_1 = [DriveBatch.from_env(env, 1, ego_agent_idx=0) for _ in range(n_prop)]
        try:
            env.reset(seed=0)
            for step_i in range(3):
                snap = env.create_snapshot()
                try:
                    arrs_n = [np.zeros(n_prop, dtype=np.float32) for _ in range(7)]
                    tr_n = np.zeros((n_prop, horizon + 1, 2), dtype=np.float32)
                    binding.vec_rollout_pdm(
                        batch_n.c_envs, snap[0], 0, vels, offs, 0, horizon, 0.2222, 1, *arrs_n, tr_n
                    )
                    for p in range(n_prop):
                        arrs_1 = [np.zeros(1, dtype=np.float32) for _ in range(7)]
                        tr_1 = np.zeros((1, horizon + 1, 2), dtype=np.float32)
                        binding.vec_rollout_pdm(
                            batches_1[p].c_envs,
                            snap[0],
                            0,
                            vels[p : p + 1],
                            offs[p : p + 1],
                            0,
                            horizon,
                            0.2222,
                            1,
                            *arrs_1,
                            tr_1,
                        )
                        for k in range(7):
                            assert arrs_n[k][p] == arrs_1[k][0], (
                                f"case={case_dir.name} step={step_i} p={p} out[{k}]: {arrs_n[k][p]} != {arrs_1[k][0]}"
                            )
                        assert np.array_equal(tr_n[p], tr_1[0]), f"traj mismatch case={case_dir.name} step={step_i} p={p}"
                finally:
                    env.free_snapshot(snap)
                env.step(np.zeros((env.num_agents, 2), dtype=np.float32))
        finally:
            batch_n.close()
            for b in batches_1:
                b.close()
            env.close()

    # 1. 1-agent map with termination_mode=1
    _assert_n_matches_single(
        tmp_path / "case_1agent",
        [_veh(1, 5.0, 0.0, 5.0, 0.0, 0.0, 90.0, 0.0)],
        cb=2,
        ob=2,
        gb=3,
        tm=1,
    )

    # 2. 2-agent map where non-ego drives straight offroad at t~2, aborting shared-bg pass mid-way
    _assert_n_matches_single(
        tmp_path / "case_2agent_early_abort",
        [
            _veh(1, 5.0, 0.0, 5.0, 0.0, 0.0, 90.0, 0.0),
            _veh(2, 25.0, 1.8, 0.0, 8.0, math.pi * 0.5, 25.0, 30.0),
        ],
        cb=2,
        ob=2,
        gb=3,
        tm=1,
    )

    # 3. Stopped ego (offroad_behavior=1, collision_behavior=1, tm=1) hit by trailing car triggering c_reset
    _assert_n_matches_single(
        tmp_path / "case_stopped_ego_hit",
        [
            _veh(1, 15.0, 2.2, 1.0, 6.0, 1.2, 90.0, 0.0),
            _veh(2, 2.0, 2.4, 8.0, 0.0, 0.0, 90.0, 2.4),
        ],
        cb=1,
        ob=1,
        gb=2,
        tm=1,
    )

    # 4. 4-agent simultaneous multi-vehicle collision killing all agents under termination_mode=1
    _assert_n_matches_single(
        tmp_path / "case_4agent_multi_coll",
        [
            _veh(1, 5.0, 0.0, 12.0, 0.0, 0.0, 90.0, 0.0),
            _veh(2, 14.0, 0.0, -8.0, 0.0, math.pi, 0.0, 0.0),
            _veh(3, 40.0, 1.0, 8.0, 0.0, 0.0, 90.0, 1.0),
            _veh(4, 48.0, 1.0, -8.0, 0.0, math.pi, 0.0, 1.0),
        ],
        cb=2,
        ob=2,
        gb=3,
        tm=1,
    )


def test_wosac_segment_bvh_utm_large_coordinates():
    """Regression test: double-precision BVH AABBs must never over-prune at UTM-scale coordinates (>= 4.2e6)."""
    import pufferlib._C  # noqa: F401
    from pufferlib.ocean.benchmark import map_metric_features

    def _dense_ref_f32(xys: torch.Tensor, segs: dict) -> torch.Tensor:
        xy_starts = segs["xy_starts"]
        ste = segs["start_to_end"]
        dot_se = segs["dot_se_se"]
        spx = xys[:, None, 0] - xy_starts[None, :, 0]
        spy = xys[:, None, 1] - xy_starts[None, :, 1]
        inv_d = torch.where(dot_se != 0.0, 1.0 / dot_se, torch.zeros_like(dot_se))
        rt = (spx * ste[None, :, 0] + spy * ste[None, :, 1]) * inv_d[None, :]
        tc = rt.clamp(0.0, 1.0)
        dx = spx - ste[None, :, 0] * tc
        dy = spy - ste[None, :, 1] * tc
        d2 = dx * dx + dy * dy
        best_k = torch.argmin(d2, dim=1)
        idx = torch.arange(xys.shape[0])
        best_d = torch.sqrt(d2[idx, best_k])
        best_rt = rt[idx, best_k]
        n_k = torch.sign(spx[idx, best_k] * ste[best_k, 1] - spy[idx, best_k] * ste[best_k, 0])
        pi = segs["prior_idx"][best_k]
        ni = segs["next_idx"][best_k]
        n_p = torch.sign((xys[:, 0] - xy_starts[pi, 0]) * ste[pi, 1] - (xys[:, 1] - xy_starts[pi, 1]) * ste[pi, 0])
        n_n = torch.sign((xys[:, 0] - xy_starts[ni, 0]) * ste[ni, 1] - (xys[:, 1] - xy_starts[ni, 1]) * ste[ni, 0])
        s_prev = torch.where(segs["is_convex_before"][best_k], torch.maximum(n_k, n_p), torch.minimum(n_k, n_p))
        s_next = torch.where(segs["is_convex_after"][best_k], torch.maximum(n_k, n_n), torch.minimum(n_k, n_n))
        sign = torch.where(
            (best_rt < 0.0) & segs["is_prior_valid"][best_k],
            s_prev,
            torch.where((best_rt > 1.0) & segs["is_next_valid"][best_k], s_next, n_k),
        )
        return best_d * sign

    rng = np.random.default_rng(2026)
    for base_y in (4.2e6, 1.0e7, -4.2e6):
        base_x = 5.5e5
        # Build >32 small segments (0.25m-0.5m) around UTM base_y so BVH must split deeply into multiple leaves
        xs, ys, lens = [], [], []
        for row in range(12):
            rx = base_x + np.arange(8, dtype=np.float64) * 0.4 + row * 1.5
            ry = base_y + np.full(8, row * 0.6, dtype=np.float64) + np.sin(np.arange(8) * 0.5) * 0.2
            xs.append(rx.astype(np.float32))
            ys.append(ry.astype(np.float32))
            lens.append(8)
        px = torch.from_numpy(np.concatenate(xs))
        py = torch.from_numpy(np.concatenate(ys))
        plens = torch.tensor(lens, dtype=torch.int64)
        segs = map_metric_features.prepare_road_edge_segments(px, py, plens)
        # Override start_to_end with sub-ULP deltas directly to reproduce float32 sx0 + ex shrinkage!
        segs_sub = dict(segs)
        segs_sub["start_to_end"] = segs["start_to_end"].clone()
        segs_sub["start_to_end"][:, 1] = 0.25  # < 0.5m ULP at y = 4.2e6
        segs_sub["dot_se_se"] = (segs_sub["start_to_end"] ** 2).sum(dim=-1)

        qx = (base_x + rng.uniform(-1.0, 22.0, size=128)).astype(np.float32)
        qy = (base_y + rng.uniform(-1.0, 9.0, size=128)).astype(np.float32)
        pts = torch.from_numpy(np.stack([qx, qy], axis=-1))

        for s_dict in (segs, segs_sub):
            got = torch.ops.pufferlib.signed_distance_to_segments_cpu(
                pts,
                s_dict["xy_starts"],
                s_dict["start_to_end"],
                s_dict["dot_se_se"],
                s_dict["prior_idx"],
                s_dict["next_idx"],
                s_dict["is_prior_valid"],
                s_dict["is_next_valid"],
                s_dict["is_convex_before"],
                s_dict["is_convex_after"],
            )
            ref = _dense_ref_f32(pts, s_dict)
            max_diff = float((got - ref).abs().max().item())
            assert max_diff < 1e-5, f"UTM BVH mismatch at base_y={base_y}: max_diff={max_diff}"
            assert int(((got > 0.0) != (ref > 0.0)).sum().item()) == 0


def test_pdm_goal_generate_new_exact_parity(tmp_path: Path):
    """Verify GOAL_GENERATE_NEW (gb=1) C fast paths in vec_rollout_pdm and vec_rollout_c_native match c_step."""
    from pufferlib.ocean.drive import binding
    from pufferlib.ocean.drive.batch_env import DriveBatch
    from pufferlib.ocean.drive.drive import Drive, save_map_binary

    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True)
    t_len = 91
    map_data = {
        "metadata": {"sdc_track_index": 0, "tracks_to_predict": [{"track_index": 0}]},
        "objects": [
            {
                "id": 1,
                "type": "vehicle",
                "position": [{"x": float(t) * 0.6, "y": 0.0, "z": 0.0} for t in range(t_len)],
                "velocity": [{"x": 6.0, "y": 0.0, "z": 0.0} for _ in range(t_len)],
                "heading": [0.0] * t_len,
                "valid": [1] * t_len,
                "width": 2.0,
                "length": 4.5,
                "height": 1.6,
                "goalPosition": {"x": 8.0, "y": 0.0, "z": 0.0},
                "mark_as_expert": 0,
            },
            {
                "id": 2,
                "type": "vehicle",
                "position": [{"x": 25.0 + float(t) * 0.4, "y": 3.5, "z": 0.0} for t in range(t_len)],
                "velocity": [{"x": 4.0, "y": 0.0, "z": 0.0} for _ in range(t_len)],
                "heading": [0.0] * t_len,
                "valid": [1] * t_len,
                "width": 2.0,
                "length": 4.5,
                "height": 1.6,
                "goalPosition": {"x": 80.0, "y": 3.5, "z": 0.0},
                "mark_as_expert": 0,
            },
        ],
        "roads": [
            {
                "id": 100,
                "type": "lane",
                "map_element_id": 2,
                "geometry": [{"x": float(x), "y": 0.0, "z": 0.0} for x in range(-10, 120, 5)],
                "exit_lanes": [],
            },
            {
                "id": 101,
                "type": "lane",
                "map_element_id": 2,
                "geometry": [{"x": float(x), "y": 3.5, "z": 0.0} for x in range(-10, 120, 5)],
                "exit_lanes": [],
            },
            {
                "id": 102,
                "type": "road_edge",
                "map_element_id": 15,
                "geometry": [{"x": float(x), "y": 7.0, "z": 0.0} for x in range(-10, 120, 5)],
            },
            {
                "id": 103,
                "type": "road_edge",
                "map_element_id": 15,
                "geometry": [{"x": float(x), "y": -4.0, "z": 0.0} for x in range(-10, 120, 5)],
            },
        ],
    }
    save_map_binary(map_data, str(split_dir / "map_000000.bin"), unique_map_id=0, trajectory_length=t_len)

    env = Drive(
        data_root=str(tmp_path),
        split="testing",
        num_maps=1,
        num_agents=2,
        use_all_maps=True,
        action_type="continuous",
        dynamics_model="classic",
        control_mode="control_vehicles",
        goal_behavior=1,
        collision_behavior=1,
        offroad_behavior=1,
        termination_mode=0,
        episode_length=60,
        init_steps=0,
    )
    N = 5
    H = 35
    vels = np.array([3.0, 5.0, 7.0, 9.0, 11.0], dtype=np.float32)
    offs = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float32)
    batch_n = DriveBatch.from_env(env, N, ego_agent_idx=0)
    batches_1 = [DriveBatch.from_env(env, 1, ego_agent_idx=0) for _ in range(N)]
    try:
        env.reset(seed=123)
        for step_target in (0, 35):  # 35 + 35 > 60 exercises mid-horizon c_reset under gb=1!
            while env.tick < step_target:
                env.step(np.zeros((env.num_agents, 2), dtype=np.float32))
            snap = env.create_snapshot()
            try:
                arrs_n = [np.zeros(N, dtype=np.float32) for _ in range(7)]
                tr_n = np.zeros((N, H + 1, 2), dtype=np.float32)
                binding.vec_rollout_pdm(
                    batch_n.c_envs, snap[0], 0, vels, offs, 0, H, 0.2222, 1, *arrs_n, tr_n
                )
                for p in range(N):
                    arrs_1 = [np.zeros(1, dtype=np.float32) for _ in range(7)]
                    tr_1 = np.zeros((1, H + 1, 2), dtype=np.float32)
                    binding.vec_rollout_pdm(
                        batches_1[p].c_envs,
                        snap[0],
                        0,
                        vels[p : p + 1],
                        offs[p : p + 1],
                        0,
                        H,
                        0.2222,
                        1,
                        *arrs_1,
                        tr_1,
                    )
                    for k in range(7):
                        assert arrs_n[k][p] == arrs_1[k][0]
                    assert np.array_equal(tr_n[p], tr_1[0])
            finally:
                env.free_snapshot(snap)

        # Verify vec_rollout_c_native under goal_behavior=1 runs cleanly and produces exact finite trajectories
        env_native = Drive(
            data_root=str(tmp_path),
            split="testing",
            num_maps=1,
            num_agents=2,
            goal_behavior=1,
            collision_behavior=2,
            offroad_behavior=2,
            termination_mode=0,
        )
        env_native.reset(seed=7)
        x_out = np.zeros((2, 2, 20), dtype=np.float32)
        y_out = np.zeros((2, 2, 20), dtype=np.float32)
        z_out = np.zeros((2, 2, 20), dtype=np.float32)
        h_out = np.zeros((2, 2, 20), dtype=np.float32)
        id_out = np.zeros((2, 2, 20), dtype=np.int32)
        binding.vec_rollout_c_native(
            env_native.c_envs, 20, 2, 1, 10.0, 2.0, 1.5, 2.0, 3.0, 7, x_out, y_out, z_out, h_out, id_out
        )
        assert np.isfinite(x_out).all() and np.isfinite(y_out).all()
        assert np.array_equal(x_out[:, 0], x_out[:, 1])
        env_native.close()
    finally:
        batch_n.close()
        for b1 in batches_1:
            b1.close()
        env.close()


def test_wosac_cpu_interaction_and_road_edge_exact_parity():
    """Verify C++20 WOSAC CPU interaction & cached-BVH road-edge kernels match pure-PyTorch references."""
    import pufferlib._C  # noqa: F401
    from pufferlib.ocean.benchmark import interaction_features, map_metric_features

    rng = np.random.default_rng(1234)
    A, R, T = 10, 4, 15
    cx = torch.from_numpy((8000.0 + rng.uniform(-30.0, 30.0, size=(A, R, T))).astype(np.float32))
    cy = torch.from_numpy((4000.0 + rng.uniform(-30.0, 30.0, size=(A, R, T))).astype(np.float32))
    length = torch.from_numpy(rng.uniform(1.0, 5.5, size=(A, R, T)).astype(np.float32))
    width = torch.from_numpy(rng.uniform(0.8, 2.4, size=(A, R, T)).astype(np.float32))
    heading = torch.from_numpy(rng.uniform(-np.pi, np.pi, size=(A, R, T)).astype(np.float32))
    valid = torch.from_numpy(rng.random(size=(A, R, T)) > 0.1)
    # Include a degenerate zero-size object (L=0, W=0) to guard against spurious NaNs
    length[3] = 0.0
    width[3] = 0.0
    eval_mask = torch.zeros(A, dtype=torch.bool)
    eval_mask[[0, 2, 3, 5, 8]] = True

    # 1. Distance to nearest object (rounding_factor = 0.0 and 0.15) vs float64 PyTorch oracle
    for crf in (0.0, 0.15):
        got_d = interaction_features.compute_distance_to_nearest_object(
            cx, cy, length, width, heading, valid, evaluated_object_mask=eval_mask, corner_rounding_factor=crf
        )
        ref_d = interaction_features.compute_distance_to_nearest_object(
            cx.double(), cy.double(), length.double(), width.double(), heading.double(), valid,
            evaluated_object_mask=eval_mask, corner_rounding_factor=crf,
        ).float()
        assert torch.equal(torch.isnan(got_d), torch.isnan(ref_d))
        fin = torch.isfinite(got_d) & torch.isfinite(ref_d)
        assert float((got_d[fin] - ref_d[fin]).abs().max().item()) < 2e-3

    # 2. Time to collision vs float64 PyTorch oracle
    got_t = interaction_features.compute_time_to_collision(
        cx, cy, length, width, heading, valid, evaluated_object_mask=eval_mask, seconds_per_step=0.1
    )
    ref_t = interaction_features.compute_time_to_collision(
        cx.double(), cy.double(), length.double(), width.double(), heading.double(), valid,
        evaluated_object_mask=eval_mask, seconds_per_step=0.1,
    ).float()
    assert torch.equal(torch.isnan(got_t), torch.isnan(ref_t))
    fin_t = torch.isfinite(got_t) & torch.isfinite(ref_t)
    assert float((got_t[fin_t] - ref_t[fin_t]).abs().max().item()) < 1e-4

    # 3. Distance to road edge (cached BVH handle + broadcast length/width shapes) vs float64 PyTorch oracle
    xs = torch.from_numpy((8000.0 + np.linspace(-40.0, 40.0, 60)).astype(np.float32))
    ys = torch.from_numpy((4000.0 + np.sin(np.linspace(0, 6, 60)) * 12.0).astype(np.float32))
    segs = map_metric_features.prepare_road_edge_segments(xs, ys, torch.tensor([30, 30], dtype=torch.int64))
    assert segs.get("_bvh_handle", -1) > 0
    segs_f64 = {k: (v.double() if isinstance(v, torch.Tensor) and v.is_floating_point() else v) for k, v in segs.items()}

    for len_in, wid_in in (
        (length, width),
        (length[:, 0, 0], width[:, 0, 0]),
        (length[:, :1, :1], width[:, :1, :1]),
    ):
        got_r = map_metric_features.compute_distance_to_road_edge_precomputed(
            cx, cy, len_in, wid_in, heading, valid, segs
        )
        ref_r = map_metric_features.compute_distance_to_road_edge_precomputed(
            cx.double(), cy.double(), len_in.double(), wid_in.double(), heading.double(), valid, segs_f64
        ).float()
        assert torch.equal(torch.isnan(got_r), torch.isnan(ref_r))
        fin_r = torch.isfinite(got_r) & torch.isfinite(ref_r)
        assert float((got_r[fin_r] - ref_r[fin_r]).abs().max().item()) < 2e-3


def test_smart_cpu_kernels_exact_parity(monkeypatch):
    """Verify SMART CPU kernels (rsqrt motion scan, Fourier sincos, radius_2d, fused edge attention)."""
    import pufferlib._C  # noqa: F401
    from pufferlib.prediction.smart import radius_ops
    from pufferlib.prediction.smart.attention_layer import AttentionLayer
    from pufferlib.prediction.smart.fourier_embedding import FourierEmbedding
    from pufferlib.prediction.trajectory_tokenizer import cal_polygon_contour, load_motion_codebook, match_tokens

    # 1. Mismatched-box motion token matching (ped + cyc + extreme coordinates > 1e4) vs brute-force float64 L2
    rng = np.random.default_rng(99)
    cb_all = load_motion_codebook()["token"]
    for key in ("veh", "ped", "cyc"):
        cb = cb_all[key]
        pos = np.cumsum(rng.normal(0.0, 0.3, size=(10, 16, 2)), axis=1).astype(np.float32)
        pos[9, 5] += 25000.0  # trigger double-precision fallback path (> 1e4)
        head = rng.uniform(-np.pi, np.pi, size=(10, 16)).astype(np.float32)
        valid = np.ones((10, 16), dtype=bool)
        tok_fast, _ = match_tokens(pos, head, valid, cb, shift=5)
        c0 = cal_polygon_contour(pos[:, 5, 0], pos[:, 5, 1], head[:, 5], 2.0, 4.8)
        dx0 = c0[:, :, 0] - pos[:, 0:1, 0].astype(np.float64)
        dy0 = c0[:, :, 1] - pos[:, 0:1, 1].astype(np.float64)
        ct, st = np.cos(head[:, 0]).astype(np.float64), np.sin(head[:, 0]).astype(np.float64)
        ql0 = np.stack([dx0 * ct[:, None] + dy0 * st[:, None], -dx0 * st[:, None] + dy0 * ct[:, None]], axis=-1)
        bf = np.sqrt(((ql0[:, None, :, :] - cb[None, :, :, :]) ** 2).sum(axis=-1)).sum(axis=-1)
        assert np.array_equal(tok_fast[:, 0].numpy(), np.argmin(bf, axis=1)), f"Mismatch on {key}"

    # 2. FourierEmbedding CPU eval (F=64 SIMD path, F=13 tail path, |ang|>8192 fallback, N=0, weight mutation)
    torch.manual_seed(0)
    for num_freq in (64, 13):
        fe = FourierEmbedding(input_dim=3, hidden_dim=64, num_freq_bands=num_freq).eval()
        x = torch.randn(320, 3)
        x[0, 0] = 50000.0  # trigger |ang| > 8192 scalar trig fallback
        with torch.no_grad():
            got = fe(continuous_inputs=x)
        # Reference via grad-enabled path (bypasses eval fast path)
        ref = fe(continuous_inputs=x.clone().requires_grad_(True)).detach()
        assert float((got - ref).abs().max().item()) < 1e-5
        # Empty input
        with torch.no_grad():
            assert fe(continuous_inputs=torch.empty(0, 3)).shape == (0, 64)
        # Weight mutation must invalidate cache
        with torch.no_grad():
            fe.freqs.weight.add_(0.25)
            got_mut = fe(continuous_inputs=x)
        ref_mut = fe(continuous_inputs=x.clone().requires_grad_(True)).detach()
        assert float((got_mut - ref_mut).abs().max().item()) < 1e-5

    # 3. radius_2d_cpu (radius + radius_graph, batched, capped, empty) vs exact PyTorch reference
    torch.manual_seed(1)
    x_pts = torch.randn(180, 2) * 15.0
    y_pts = torch.randn(95, 2) * 15.0
    bx = torch.cat([torch.zeros(70, dtype=torch.long), torch.ones(110, dtype=torch.long)])
    by = torch.cat([torch.zeros(40, dtype=torch.long), torch.ones(55, dtype=torch.long)])
    e_fast = radius_ops.radius(x_pts, y_pts, r=12.0, batch_x=bx, batch_y=by, max_num_neighbors=16)
    eg_fast = radius_ops.radius_graph(x_pts, r=10.0, batch=bx, loop=False, max_num_neighbors=12)
    assert radius_ops.radius(torch.empty(0, 2), torch.empty(0, 2), r=5.0).shape == (2, 0)
    with monkeypatch.context() as mp:
        mp.setattr(radius_ops, "_get_cpu_radius_op", lambda: None)
        e_ref = radius_ops.radius(x_pts, y_pts, r=12.0, batch_x=bx, batch_y=by, max_num_neighbors=16)
        eg_ref = radius_ops.radius_graph(x_pts, r=10.0, batch=bx, loop=False, max_num_neighbors=12)
    assert torch.equal(e_fast, e_ref)
    assert torch.equal(eg_fast, eg_ref)

    # 4. AttentionLayer CPU eval (H=8/D=8 AVX2 + generic H=4/D=12, sorted & unsorted dst, pos_emb T/F, weight mutation)
    torch.manual_seed(2)
    for num_heads, head_dim, has_pos, sort_dst in (
        (8, 8, True, True),
        (8, 8, True, False),
        (8, 8, False, True),
        (4, 12, True, True),
    ):
        hd = num_heads * head_dim
        layer = AttentionLayer(
            hidden_dim=hd, num_heads=num_heads, head_dim=head_dim, dropout=0.0, bipartite=True, has_pos_emb=has_pos
        ).eval()
        x_src = torch.randn(48, hd)
        x_dst = torch.randn(32, hd)
        src_idx = torch.randint(0, 48, (420,))
        dst_idx = torch.randint(0, 32, (420,))
        if sort_dst:
            dst_idx, _ = torch.sort(dst_idx)
        edge_index = torch.stack([src_idx, dst_idx], dim=0)
        r_feat = torch.randn(420, hd) if has_pos else None

        with torch.no_grad():
            got = layer((x_src, x_dst), r_feat, edge_index)
        ref = layer(
            (x_src.clone().requires_grad_(True), x_dst.clone().requires_grad_(True)),
            r_feat.clone().requires_grad_(True) if r_feat is not None else None,
            edge_index,
        ).detach()
        assert float((got - ref).abs().max().item()) < 1e-5
        if has_pos:
            with torch.no_grad():
                layer.to_v_r.bias.add_(0.5)
                got2 = layer((x_src, x_dst), r_feat, edge_index)
            ref2 = layer(
                (x_src.clone().requires_grad_(True), x_dst.clone().requires_grad_(True)),
                r_feat.clone().requires_grad_(True),
                edge_index,
            ).detach()
            assert float((got2 - ref2).abs().max().item()) < 1e-5


def test_womd_crc32c_and_tfrecord_parity(tmp_path: Path):
    """Verify hardware/C CRC32C and TFRecord reader match pure-Python CRC32C and detect corruption."""
    import struct
    import sys

    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from data_utils.womd.tfrecord_reader import _crc32c_python, crc32c, iter_tfrecord, masked_crc32c

    assert crc32c(b"123456789") == 0xE3069283
    for payload in (b"", b"x", b"0123456", b"01234567", bytes(range(256)) * 33 + b"tail"):
        expected = _crc32c_python(payload)
        assert crc32c(payload) == expected
        assert crc32c(bytearray(payload)) == expected
        assert crc32c(memoryview(payload)) == expected
        if len(payload) > 4:
            assert crc32c(memoryview(payload)[1::2]) == _crc32c_python(memoryview(payload)[1::2])

    # Write a 2-record TFRecord and confirm roundtrip + corrupted-CRC rejection
    p = tmp_path / "sample.tfrecord"
    recs = [b"record-alpha", bytes(range(256)) * 20]
    raw = bytearray()
    for r in recs:
        hdr = struct.pack("<Q", len(r))
        raw += hdr + struct.pack("<I", masked_crc32c(hdr)) + r + struct.pack("<I", masked_crc32c(r))
    p.write_bytes(bytes(raw))
    assert list(iter_tfrecord(p, verify_crc=True)) == recs

    bad = bytearray(raw)
    bad[-5] ^= 0x01
    p_bad = tmp_path / "corrupt.tfrecord"
    p_bad.write_bytes(bytes(bad))
    with pytest.raises(ValueError, match="payload CRC32C mismatch"):
        list(iter_tfrecord(p_bad, verify_crc=True))


def test_evaluator_metrics_no_runtime_warning_on_inf_goal_distance(tmp_path: Path):
    """Regression test: inf final_goal_distance (step-0 termination) must not emit NumPy subtract RuntimeWarning."""
    import math
    import warnings

    from pufferlib.evaluation.config import EvaluatorConfig
    from pufferlib.evaluation.evaluator import Evaluator
    from pufferlib.evaluation.metrics import MapMetrics, MetricsWriter
    from pufferlib.ocean.drive.drive import save_map_binary
    from pufferlib.planning.idm import IDMPlanner

    # 1. Direct MetricsWriter check with mixed finite + inf goal distances
    m_fin = MapMetrics(map_id=0, total_reward=1.0, num_steps=10, goal_reached=True, final_goal_distance=0.15)
    m_inf = MapMetrics(map_id=1, total_reward=-1.0, num_steps=1, goal_reached=False, final_goal_distance=float("inf"))
    writer = MetricsWriter(str(tmp_path / "writer_out"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        writer.write_summary([m_fin, m_inf])
        summary = writer.compute_summary_dict([m_fin, m_inf])
        summary_fin = writer.compute_summary_dict([m_fin, MapMetrics(map_id=2, total_reward=0.5, num_steps=5, final_goal_distance=0.35)])

    rt_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert not rt_warns, f"Unexpected RuntimeWarning(s): {[str(w.message) for w in rt_warns]}"
    assert math.isinf(summary["goal_distance"]["mean"])
    assert math.isnan(summary["goal_distance"]["std"])
    assert summary["goal_distance"]["min"] == pytest.approx(0.15)
    assert summary_fin["goal_distance"]["std"] == pytest.approx(float(np.std([0.15, 0.35])))

    # 2. End-to-end Evaluator.run() with a map where ego spawns in immediate collision (step-0 done -> inf goal_dist)
    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True)
    t_len = 20

    def _mk_map(step0_done: bool):
        gx = 0.1 if step0_done else 40.0
        return {
            "metadata": {"sdc_track_index": 0, "tracks_to_predict": [{"track_index": 0}]},
            "objects": [
                {
                    "id": 1,
                    "type": "vehicle",
                    "position": [{"x": float(t) * 0.5, "y": 0.0, "z": 0.0} for t in range(t_len)],
                    "velocity": [{"x": 5.0, "y": 0.0, "z": 0.0} for _ in range(t_len)],
                    "heading": [0.0] * t_len,
                    "valid": [1] * t_len,
                    "width": 2.0,
                    "length": 4.5,
                    "height": 1.6,
                    "goalPosition": {"x": gx, "y": 0.0, "z": 0.0},
                    "mark_as_expert": 0,
                },
                {
                    "id": 2,
                    "type": "vehicle",
                    "position": [{"x": 30.0 + float(t) * 0.1, "y": 0.0, "z": 0.0} for t in range(t_len)],
                    "velocity": [{"x": 1.0, "y": 0.0, "z": 0.0} for _ in range(t_len)],
                    "heading": [0.0] * t_len,
                    "valid": [1] * t_len,
                    "width": 2.0,
                    "length": 4.5,
                    "height": 1.6,
                    "goalPosition": {"x": 50.0, "y": 0.0, "z": 0.0},
                    "mark_as_expert": 0,
                },
            ],
            "roads": [
                {
                    "id": 100,
                    "type": "lane",
                    "map_element_id": 2,
                    "geometry": [{"x": float(x), "y": 0.0, "z": 0.0} for x in range(-10, 70, 5)],
                    "exit_lanes": [],
                }
            ],
        }

    save_map_binary(_mk_map(step0_done=True), str(split_dir / "map_000000.bin"), unique_map_id=0, trajectory_length=t_len)
    save_map_binary(_mk_map(step0_done=False), str(split_dir / "map_000001.bin"), unique_map_id=1, trajectory_length=t_len)

    old_root = os.environ.get("DRIVE_BINARIES_DATA_ROOT")
    os.environ["DRIVE_BINARIES_DATA_ROOT"] = str(tmp_path)
    try:
        ecfg = EvaluatorConfig(
            split="testing",
            episode_length=15,
            action_type="continuous",
            goal_behavior=3,
            termination_mode=1,
            collision_behavior=2,
            offroad_behavior=2,
            output_dir=str(tmp_path / "eval_out"),
            viz=False,
            env_reward_overrides={"num_maps": 1},
        )
        lb = np.array([-1.0, -1.0], dtype=np.float32)
        ub = np.array([1.0, 1.0], dtype=np.float32)
        ev = Evaluator(
            ecfg,
            ego_planner_factory=lambda env, _ac, _other, ego_i: IDMPlanner(
                env=env, agent_indices=[ego_i], horizon=1, action_lb=lb, action_ub=ub
            ),
            other_planner_factory=lambda env, _ac, ego_i: IDMPlanner(
                env=env,
                agent_indices=[i for i in range(env.num_agents) if i != ego_i],
                horizon=1,
                action_lb=lb,
                action_ub=ub,
            ),
        )
        with warnings.catch_warnings(record=True) as ev_caught:
            warnings.simplefilter("always")
            ev.run([0, 1])
    finally:
        if old_root is None:
            os.environ.pop("DRIVE_BINARIES_DATA_ROOT", None)
        else:
            os.environ["DRIVE_BINARIES_DATA_ROOT"] = old_root

    ev_rt_warns = [w for w in ev_caught if issubclass(w.category, RuntimeWarning)]
    assert not ev_rt_warns, f"Evaluator emitted RuntimeWarning(s): {[str(w.message) for w in ev_rt_warns]}"
    assert any(math.isinf(m.final_goal_distance) for m in ev.all_metrics)


def test_multiprocessing_shutdown_zero_leaked_semaphores(tmp_path: Path):
    """Regression test: graceful Pool close+join and vector.Multiprocessing.close leak zero POSIX semaphores."""
    import json
    import subprocess
    import sys

    json_dir = tmp_path / "json_maps"
    bin_dir = tmp_path / "testing"
    json_dir.mkdir(parents=True)
    bin_dir.mkdir(parents=True)
    t_len = 20
    sample_map = {
        "metadata": {"sdc_track_index": 0, "tracks_to_predict": [{"track_index": 0}]},
        "objects": [
            {
                "id": 1,
                "type": "vehicle",
                "position": [{"x": float(t) * 0.5, "y": 0.0, "z": 0.0} for t in range(t_len)],
                "velocity": [{"x": 5.0, "y": 0.0, "z": 0.0} for _ in range(t_len)],
                "heading": [0.0] * t_len,
                "valid": [1] * t_len,
                "width": 2.0,
                "length": 4.5,
                "height": 1.6,
                "goalPosition": {"x": 30.0, "y": 0.0, "z": 0.0},
                "mark_as_expert": 0,
            }
        ],
        "roads": [
            {
                "id": 100,
                "type": "lane",
                "map_element_id": 2,
                "geometry": [{"x": float(x), "y": 0.0, "z": 0.0} for x in range(-10, 60, 5)],
                "exit_lanes": [],
            }
        ],
    }
    for idx in range(2):
        (json_dir / f"scene_{idx:03d}.json").write_text(json.dumps(sample_map))

    # Subprocess checks process_all_maps (Pool close+join) + vector.Multiprocessing (context manager close)
    # + spawn Pool with graceful close+join
    probe = tmp_path / "mp_clean_probe.py"
    probe.write_text(
        "import multiprocessing as mp\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        "import pufferlib.vector\n"
        "from pufferlib.ocean.drive.drive import Drive, process_all_maps\n"
        "\n"
        "def _spawn_worker(x):\n"
        "    import torch\n"
        "    return int(torch.tensor([x]).sum().item())\n"
        "\n"
        "def _make_env(**kw):\n"
        f"    return Drive(data_root={str(tmp_path)!r}, split='testing', num_maps=1, num_agents=1, use_all_maps=True, action_type='continuous', **kw)\n"
        "\n"
        "if __name__ == '__main__':\n"
        f"    process_all_maps(Path({str(json_dir)!r}), Path({str(bin_dir)!r}), max_maps=2, num_workers=2, trajectory_length={t_len})\n"
        "    with pufferlib.vector.make(_make_env, backend=pufferlib.vector.Multiprocessing, num_envs=2, num_workers=2) as vec:\n"
        "        vec.reset(seed=0)\n"
        "        vec.step(np.zeros((vec.num_agents, 2), dtype=np.float32))\n"
        "    ctx = mp.get_context('spawn')\n"
        "    pool = ctx.Pool(2)\n"
        "    try:\n"
        "        assert pool.map(_spawn_worker, [1, 2]) == [1, 2]\n"
        "        pool.close()\n"
        "        pool.join()\n"
        "    except BaseException:\n"
        "        pool.terminate()\n"
        "        pool.join()\n"
        "        raise\n"
    )
    shm_dir = Path("/dev/shm")
    before_sems = {p.name for p in shm_dir.glob("sem.mp-*")} if shm_dir.is_dir() else set()
    res = subprocess.run(
        [sys.executable, str(probe)],
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        check=False,
    )
    after_sems = {p.name for p in shm_dir.glob("sem.mp-*")} if shm_dir.is_dir() else set()
    assert res.returncode == 0, f"mp probe failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "leaked semaphore" not in res.stderr, f"Semaphore leak detected:\n{res.stderr}"
    assert "resource_tracker" not in res.stderr, f"resource_tracker warning detected:\n{res.stderr}"
    assert "RuntimeWarning" not in res.stderr, f"RuntimeWarning detected:\n{res.stderr}"
    # Verify no newly created /dev/shm/sem.mp-* files remain from our test
    leaked_files = after_sems - before_sems
    assert not leaked_files, f"Leftover /dev/shm semaphores: {leaked_files}"


def test_smart_motion_token_large_coord_exact_parity():
    """Regression [Major-1]: SMART motion token SIMD rsqrt scan stays bit-exact at coords in [1024, 10000)."""
    import pufferlib._C  # noqa: F401

    match_step_op = torch.ops.pufferlib.match_tokens_step_cpu
    rng = np.random.default_rng(2026)

    for base in (1024.0, 2048.0, 4096.0, 8200.0):
        # Construct K=512 codebook near `base` with tight near-tied distances and mismatched box size
        # so the 2D centroid KD-tree bails out into the AVX-512/AVX2 rsqrt-filtered SIMD scan.
        K = 512
        offsets = rng.uniform(-0.05, 0.05, size=(K, 4, 2))
        cb = np.full((K, 4, 2), base, dtype=np.float64) + offsets
        # Plant an exact winning token at the very end (idx=K-1) differing by < 2e-3 from competitors
        q_box = np.array(
            [
                [base + 2.4, base + 1.0],
                [base - 2.4, base + 1.0],
                [base - 2.4, base - 1.0],
                [base + 2.4, base - 1.0],
            ],
            dtype=np.float64,
        )
        cb[K - 1] = np.full((4, 2), base, dtype=np.float64)
        # Put closely competing tokens around idx=0..K-2 within ~1e-3 of idx=K-1
        cb[0] = cb[K - 1] + np.array([[0.002, 0.002]] * 4)
        cb_t = torch.from_numpy(cb)
        cb_sum_t = cb_t.sum(dim=1).contiguous()

        # Multiple queries around q_box + exact query near cb[K-1]
        queries = np.stack(
            [
                q_box,
                q_box + 0.0007,
                cb[K - 1] + np.array([[1e-4, -1e-4]] * 4),
                cb[K - 1] + np.array([[0.0, 0.0]] * 4),
            ],
            axis=0,
        )
        q_t = torch.from_numpy(queries)

        got = match_step_op(q_t, cb_t, cb_sum_t)
        # Exact float64 reference
        diff = q_t[:, None, :, :] - cb_t[None, :, :, :]
        dists = torch.sqrt((diff * diff).sum(dim=-1)).sum(dim=-1)
        ref = torch.argmin(dists, dim=-1)
        assert torch.equal(got, ref), f"Mismatch at base={base}: got={got.tolist()} vs ref={ref.tolist()}"

    # Also verify NaN in any single query coordinate falls back safely without UB/crash
    cb_small = torch.from_numpy(rng.uniform(-5.0, 5.0, size=(64, 4, 2)))
    cb_small_sum = cb_small.sum(dim=1).contiguous()
    q_nan = torch.zeros((2, 4, 2), dtype=torch.float64)
    q_nan[0, 3, 1] = float("nan")
    got_nan = match_step_op(q_nan, cb_small, cb_small_sum)
    assert got_nan.shape == (2,)
    assert 0 <= int(got_nan[0].item()) < 64 and 0 <= int(got_nan[1].item()) < 64


def test_smart_cpu_weight_data_inplace_mutation_parity():
    """Regression [Major-2]: AttentionLayer and FourierEmbedding reflect .data in-place weight mutations."""
    from pufferlib.prediction.smart.attention_layer import AttentionLayer
    from pufferlib.prediction.smart.fourier_embedding import FourierEmbedding

    torch.manual_seed(42)

    # 1. AttentionLayer (has_pos_emb=True, CPU eval) under param.data.mul_(2.0)
    layer = AttentionLayer(hidden_dim=64, num_heads=8, head_dim=8, dropout=0.0, bipartite=True, has_pos_emb=True).eval()
    x_src = torch.randn(24, 64)
    x_dst = torch.randn(16, 64)
    r = torch.randn(96, 64)
    dst = torch.repeat_interleave(torch.arange(16), 6)
    src = torch.randint(0, 24, (96,))
    edge_index = torch.stack((src, dst), dim=0)

    def _ref_attn(mod, xs, xd, rel, ei):
        # Enable grad temporarily to bypass eval C++ fast path and run exact PyTorch reference
        with torch.enable_grad():
            return mod((xs, xd), rel, ei).detach()

    with torch.no_grad():
        # Warm initial forward
        y0_fast = layer((x_src, x_dst), r, edge_index)
        y0_ref = _ref_attn(layer, x_src, x_dst, r, edge_index)
        assert float((y0_fast - y0_ref).abs().max().item()) < 1e-4

        # Mutate via .data (does NOT increment tensor._version!)
        layer.to_k_r.weight.data.mul_(2.0)
        layer.to_v_r.weight.data.mul_(2.0)
        layer.to_v_r.bias.data.add_(0.5)
        layer.attn_prenorm_r.weight.data.mul_(1.5)

        y1_fast = layer((x_src, x_dst), r, edge_index)
        y1_ref = _ref_attn(layer, x_src, x_dst, r, edge_index)
        err_attn = float((y1_fast - y1_ref).abs().max().item())
        assert err_attn < 1e-4, f"Stale AttentionLayer CPU r-weights after .data mutation: max err={err_attn}"

    # 2. FourierEmbedding for D=1 and D=3 under param.data.mul_(2.0)
    for d_in in (1, 3):
        fe = FourierEmbedding(input_dim=d_in, hidden_dim=64, num_freq_bands=64).eval()
        c_in = torch.randn(48, d_in)

        def _ref_fe(mod, cin):
            with torch.enable_grad():
                return mod(cin).detach()

        with torch.no_grad():
            f0_fast = fe(c_in)
            f0_ref = _ref_fe(fe, c_in)
            assert float((f0_fast - f0_ref).abs().max().item()) < 1e-4

            fe.freqs.weight.data.mul_(2.0)
            fe.mlps[0][0].weight.data.mul_(2.0)
            fe.mlps[0][3].weight.data.mul_(2.0)

            f1_fast = fe(c_in)
            f1_ref = _ref_fe(fe, c_in)
            err_fe = float((f1_fast - f1_ref).abs().max().item())
            assert err_fe < 1e-4, f"Stale FourierEmbedding(D={d_in}) weights after .data mutation: max err={err_fe}"


def test_vector_mp_close_after_send_without_recv_is_fast(tmp_path: Path):
    """Regression [Minor-1]: vector.Multiprocessing.close() after send() without recv() does not stall 5s/worker."""
    import subprocess
    import sys

    probe = tmp_path / "mp_send_close_probe.py"
    probe.write_text(
        "import time\n"
        "import gymnasium\n"
        "import numpy as np\n"
        "import pufferlib\n"
        "import pufferlib.vector\n"
        "\n"
        "class SlowStepEnv(pufferlib.PufferEnv):\n"
        "    def __init__(self, buf=None, seed=0):\n"
        "        self.single_observation_space = gymnasium.spaces.Box(low=-1, high=1, shape=(4,), dtype=np.float32)\n"
        "        self.single_action_space = gymnasium.spaces.Discrete(2)\n"
        "        self.num_agents = 1\n"
        "        super().__init__(buf)\n"
        "\n"
        "    def reset(self, seed=0):\n"
        "        self.observations[:] = 0.0\n"
        "        return self.observations, []\n"
        "\n"
        "    def step(self, actions):\n"
        "        time.sleep(0.08)\n"
        "        self.observations[:] = 1.0\n"
        "        self.rewards[:] = 0.0\n"
        "        self.terminals[:] = False\n"
        "        self.truncations[:] = False\n"
        "        return self.observations, self.rewards, self.terminals, self.truncations, [{'ok': 1}]\n"
        "\n"
        "    def close(self):\n"
        "        pass\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    vec = pufferlib.vector.make(SlowStepEnv, backend=pufferlib.vector.Multiprocessing, num_envs=2, num_workers=2)\n"
        "    vec.async_reset(seed=0)\n"
        "    vec.recv()\n"
        "    vec.send(np.zeros((vec.num_agents,), dtype=np.int64))\n"
        "    time.sleep(0.01)\n"
        "    t0 = time.monotonic()\n"
        "    vec.close()\n"
        "    elapsed = time.monotonic() - t0\n"
        "    assert elapsed < 1.5, f'close() stalled after send() without recv(): {elapsed:.2f}s'\n"
    )
    res = subprocess.run(
        [sys.executable, str(probe)],
        capture_output=True,
        text=True,
        timeout=30,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        check=False,
    )
    assert res.returncode == 0, f"probe failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "leaked semaphore" not in res.stderr, f"Semaphore leak detected:\n{res.stderr}"


def test_wosac_cpu_extreme_distance_clamp_and_bvh_validation():
    """Regression [Minor-2]: WOSAC distance clamps >1e10 to EXTREMELY_LARGE_DISTANCE and validates BVH inputs."""
    import pufferlib._C  # noqa: F401
    from pufferlib.ocean.benchmark.interaction_features import (
        EXTREMELY_LARGE_DISTANCE,
        compute_distance_to_nearest_object,
        compute_signed_distances,
    )

    # Agents separated by 2e10 (> EXTREMELY_LARGE_DISTANCE = 1e10)
    cx = torch.tensor([[[0.0]], [[2.0e10]]], dtype=torch.float32)
    cy = torch.zeros((2, 1, 1), dtype=torch.float32)
    length = torch.full((2, 1, 1), 4.5, dtype=torch.float32)
    width = torch.full((2, 1, 1), 2.0, dtype=torch.float32)
    heading = torch.zeros((2, 1, 1), dtype=torch.float32)
    valid = torch.ones((2, 1, 1), dtype=torch.bool)
    ev_mask = torch.tensor([True, True], dtype=torch.bool)

    got = compute_distance_to_nearest_object(cx, cy, length, width, heading, valid, ev_mask)
    ref = compute_signed_distances(cx, cy, length, width, heading, valid, ev_mask).amin(dim=1)
    assert torch.equal(got, ref), f"Expected clamp to {EXTREMELY_LARGE_DISTANCE}, got {got} vs ref {ref}"
    assert float(got[0, 0, 0].item()) == EXTREMELY_LARGE_DISTANCE

    # prepare_road_edge_bvh_cpu dtype/shape guards
    prep_op = torch.ops.pufferlib.prepare_road_edge_bvh_cpu
    ok_f2 = torch.zeros((4, 2), dtype=torch.float32)
    ok_f1 = torch.ones((4,), dtype=torch.float32)
    ok_i1 = torch.zeros((4,), dtype=torch.int64)
    ok_b1 = torch.zeros((4,), dtype=torch.bool)
    assert prep_op(ok_f2, ok_f2, ok_f1, ok_i1, ok_i1, ok_b1, ok_b1, ok_b1, ok_b1) > 0
    # Wrong dtype (float64)
    with pytest.raises(RuntimeError):
        prep_op(ok_f2.double(), ok_f2, ok_f1, ok_i1, ok_i1, ok_b1, ok_b1, ok_b1, ok_b1)
    # Wrong shape (S mismatch)
    with pytest.raises(RuntimeError):
        prep_op(ok_f2, torch.zeros((3, 2), dtype=torch.float32), ok_f1, ok_i1, ok_i1, ok_b1, ok_b1, ok_b1, ok_b1)
    # Wrong mask dtype (int64 instead of bool)
    with pytest.raises(RuntimeError):
        prep_op(ok_f2, ok_f2, ok_f1, ok_i1, ok_i1, ok_i1, ok_b1, ok_b1, ok_b1)


def test_drive_obs_ego_only_snapshot_and_pdm_collision_exact_parity(tmp_path: Path):
    """Verify obs_ego_only, scalar goals/speeds bindings, include_obs=False snapshot, and PDM collision fallback."""
    from pufferlib.ocean.drive import binding
    from pufferlib.ocean.drive.batch_env import DriveBatch
    from pufferlib.ocean.drive.drive import Drive, save_map_binary

    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True)
    t_len = 60
    # 3 vehicles: ego heads straight toward vehicle 1 (head-on collision) while vehicle 2 stays alive
    map_data = {
        "metadata": {"sdc_track_index": 0, "tracks_to_predict": [{"track_index": 0}]},
        "objects": [
            {
                "id": 1,
                "type": "vehicle",
                "position": [{"x": float(t) * 0.8, "y": 0.0, "z": 0.0} for t in range(t_len)],
                "velocity": [{"x": 8.0, "y": 0.0, "z": 0.0} for _ in range(t_len)],
                "heading": [-0.0] * t_len,
                "valid": [1] * t_len,
                "width": 2.0,
                "length": 4.5,
                "height": 1.6,
                "goalPosition": {"x": 50.0, "y": 0.0, "z": 0.0},
                "mark_as_expert": 0,
            },
            {
                "id": 2,
                "type": "vehicle",
                "position": [{"x": 14.0 - float(t) * 0.4, "y": 0.0, "z": 0.0} for t in range(t_len)],
                "velocity": [{"x": -4.0, "y": 0.0, "z": 0.0} for _ in range(t_len)],
                "heading": [float(np.pi)] * t_len,
                "valid": [1] * t_len,
                "width": 2.0,
                "length": 4.5,
                "height": 1.6,
                "goalPosition": {"x": -20.0, "y": 0.0, "z": 0.0},
                "mark_as_expert": 0,
            },
            {
                "id": 3,
                "type": "vehicle",
                "position": [{"x": 5.0 + float(t) * 0.3, "y": 3.5, "z": 0.0} for t in range(t_len)],
                "velocity": [{"x": 3.0, "y": 0.0, "z": 0.0} for _ in range(t_len)],
                "heading": [0.0] * t_len,
                "valid": [1] * t_len,
                "width": 2.0,
                "length": 4.5,
                "height": 1.6,
                "goalPosition": {"x": 60.0, "y": 3.5, "z": 0.0},
                "mark_as_expert": 0,
            },
        ],
        "roads": [
            {
                "id": 100,
                "type": "lane",
                "map_element_id": 2,
                "geometry": [{"x": float(x), "y": 0.0, "z": 0.0} for x in range(-20, 80, 5)],
                "exit_lanes": [],
            },
            {
                "id": 101,
                "type": "lane",
                "map_element_id": 2,
                "geometry": [{"x": float(x), "y": 3.5, "z": 0.0} for x in range(-20, 80, 5)],
                "exit_lanes": [],
            },
            {
                "id": 102,
                "type": "road_edge",
                "map_element_id": 15,
                "geometry": [{"x": float(x), "y": 7.0, "z": 0.0} for x in range(-20, 80, 5)],
            },
            {
                "id": 103,
                "type": "road_edge",
                "map_element_id": 15,
                "geometry": [{"x": float(x), "y": -4.0, "z": 0.0} for x in range(-20, 80, 5)],
            },
        ],
    }
    save_map_binary(map_data, str(split_dir / "map_000000.bin"), unique_map_id=0, trajectory_length=t_len)

    kwargs = dict(
        data_root=str(tmp_path),
        split="testing",
        num_maps=1,
        num_agents=3,
        use_all_maps=True,
        action_type="continuous",
        dynamics_model="classic",
        control_mode="control_vehicles",
        goal_behavior=3,
        collision_behavior=1,
        offroad_behavior=1,
        termination_mode=0,
        episode_length=t_len,
        init_steps=0,
    )
    env_full = Drive(**kwargs)
    env_ego = Drive(**kwargs)
    try:
        obs_f, _ = env_full.reset(seed=7)
        binding.vec_set_obs_ego_only(env_ego.c_envs, 0)
        obs_e, _ = env_ego.reset(seed=7)
        assert np.array_equal(obs_f[0], obs_e[0]), "obs_ego_only mismatch at reset"

        # Step with exact zero steering (exercises zero-steering fast path with -0.0f heading)
        act = np.array([[0.5, 0.0], [0.0, 0.0], [0.2, 0.0]], dtype=np.float32)
        for _ in range(10):
            obs_f, rew_f, term_f, trunc_f, _ = env_full.step(act)
            obs_e, rew_e, term_e, trunc_e, _ = env_ego.step(act)
            assert np.array_equal(obs_f[0], obs_e[0])
            assert np.array_equal(rew_f, rew_e)
            assert np.array_equal(term_f, term_e)
            assert np.array_equal(trunc_f, trunc_e)
            g_scalar = binding.vec_get_ego_goals_reached(env_full.c_envs, 0)
            g_dict = binding.vec_get_agent_log(env_full.c_envs, 0)["goals_reached_this_episode"]
            assert g_scalar == g_dict
            spd_buf = np.empty(3, dtype=np.float32)
            n_sp = binding.vec_get_active_agent_speeds(env_full.c_envs, 0, spd_buf)
            kin_buf = np.empty((3, 8), dtype=np.float32)
            binding.vec_get_eval_step_snapshot(env_full.c_envs, 0, kin_buf)
            act_ids = binding.vec_get_active_agent_indices(env_full.c_envs, 0)
            assert n_sp == 3
            assert np.allclose(spd_buf, np.hypot(kin_buf[act_ids, 2], kin_buf[act_ids, 3]), atol=1e-6)

        # Verify include_obs=False snapshot + PDM collision fallback exact parity (batch vs 1-env)
        env_full.reset(seed=7)
        snap_no_obs = env_full.create_snapshot(include_obs=False)
        snap_with_obs = env_full.create_snapshot(include_obs=True)
        N = 4
        H = 30
        vels = np.array([2.0, 6.0, 10.0, 14.0], dtype=np.float32)
        offs = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        batch_n = DriveBatch.from_env(env_full, N, ego_agent_idx=0)
        batches_1 = [DriveBatch.from_env(env_full, 1, ego_agent_idx=0) for _ in range(N)]
        try:
            arrs_n = [np.zeros(N, dtype=np.float32) for _ in range(7)]
            tr_n = np.zeros((N, H + 1, 2), dtype=np.float32)
            binding.vec_rollout_pdm(
                batch_n.c_envs, snap_no_obs[0], 0, vels, offs, 0, H, 0.2222, 1, *arrs_n, tr_n
            )
            for p in range(N):
                arrs_1 = [np.zeros(1, dtype=np.float32) for _ in range(7)]
                tr_1 = np.zeros((1, H + 1, 2), dtype=np.float32)
                binding.vec_rollout_pdm(
                    batches_1[p].c_envs,
                    snap_with_obs[0],
                    0,
                    vels[p : p + 1],
                    offs[p : p + 1],
                    0,
                    H,
                    0.2222,
                    1,
                    *arrs_1,
                    tr_1,
                )
                for k in range(7):
                    assert arrs_n[k][p] == arrs_1[k][0]
                assert np.array_equal(tr_n[p], tr_1[0])
        finally:
            env_full.free_snapshot(snap_no_obs)
            env_full.free_snapshot(snap_with_obs)
            batch_n.close()
            for b1 in batches_1:
                b1.close()
    finally:
        env_full.close()
        env_ego.close()


def test_evaluator_running_stats_and_collision_classifier_adversarial():
    """Verify O(1) Welford _RunningScalarStats and vectorized collision_classifier edge cases."""
    from pufferlib.evaluation.collision_classifier import (
        _min_point_to_polyline_dist_sq_np,
        _nearest_lane_heading,
        ego_crossed_lane_divider,
    )
    from pufferlib.evaluation.evaluator import _RunningScalarStats

    # 1. _RunningScalarStats parity including large offsets, constant series, and non-finite tracking
    rs = _RunningScalarStats()
    assert rs.to_dict() == {"mean": 0, "std": 0, "min": 0, "max": 0}
    vals = [1e8 + 1.0, 1e8 + 2.5, 1e8 + 4.0, 1e8 + 1.5]
    for v in vals:
        rs.add(v)
    arr = np.array(vals, dtype=np.float64)
    d = rs.to_dict()
    assert abs(d["mean"] - float(np.mean(arr))) < 1e-6
    assert abs(d["std"] - float(np.std(arr))) < 1e-6
    assert d["min"] == float(np.min(arr)) and d["max"] == float(np.max(arr))

    rs_nf = _RunningScalarStats()
    rs_nf.add(1.0)
    rs_nf.add(float("nan"))
    assert np.isnan(rs_nf.to_dict()["std"])

    rs_one = _RunningScalarStats()
    rs_one.add(42.0)
    assert rs_one.to_dict() == {"mean": 42.0, "std": 0.0, "min": 42.0, "max": 42.0}

    # 2. Vectorized collision_classifier edge cases: empty, 1-point, zero-length segment, exact parity
    assert _min_point_to_polyline_dist_sq_np(1.0, 2.0, np.empty(0), np.empty(0)) == float("inf")
    assert _min_point_to_polyline_dist_sq_np(1.0, 2.0, np.array([4.0]), np.array([6.0])) == pytest.approx(25.0)
    assert _min_point_to_polyline_dist_sq_np(1.0, 2.0, np.array([4.0, 4.0]), np.array([6.0, 6.0])) == pytest.approx(25.0)

    lane_a = {"type": 4, "traj_x": [0.0, 10.0, 20.0], "traj_y": [0.0, 0.0, 0.0]}
    lane_b = {"type": 4, "traj_x": [0.0, 10.0, 20.0], "traj_y": [3.6, 3.6, 3.6]}
    lane_empty = {"type": 4, "traj_x": [], "traj_y": []}
    lanes = [lane_empty, lane_a, lane_b]
    assert ego_crossed_lane_divider([(5.0, 1.8)], 2.0, lanes) is True
    assert ego_crossed_lane_divider([(5.0, 0.0)], 2.0, lanes) is False
    assert ego_crossed_lane_divider([(5.0, 1.8)], 2.0, []) is False
    assert _nearest_lane_heading(5.0, 0.1, lanes) == pytest.approx(0.0, abs=1e-6)
    assert _nearest_lane_heading(500.0, 500.0, [lane_empty]) is None


def test_wosac_bvh_only_stationary_and_multithread_exact_parity():
    """Verify polyline-direct BVH, 4-corner joint traversal, stationary cache, and 1t vs 4t determinism."""
    import pufferlib._C  # noqa: F401
    from pufferlib.ocean.benchmark import map_metric_features

    rng = np.random.default_rng(99)
    # Build cyclic + non-cyclic + 1-point polylines at UTM-scale coordinates
    base_x, base_y = 5.5e5, 4.2e6
    theta = np.linspace(0.0, 2.0 * np.pi, 20, dtype=np.float64)
    p0x = (base_x + np.cos(theta) * 15.0).astype(np.float32)
    p0y = (base_y + np.sin(theta) * 15.0).astype(np.float32)
    p0x[-1] = p0x[0]
    p0y[-1] = p0y[0]
    p1x = (base_x + np.linspace(-25.0, 25.0, 15)).astype(np.float32)
    p1y = (base_y + np.full(15, 22.0)).astype(np.float32)
    p2x = np.array([base_x], dtype=np.float32)
    p2y = np.array([base_y], dtype=np.float32)

    px = torch.from_numpy(np.concatenate([p0x, p1x, p2x]))
    py = torch.from_numpy(np.concatenate([p0y, p1y, p2y]))
    plens = torch.tensor([len(p0x), len(p1x), 1], dtype=torch.int64)

    segs_full = map_metric_features.prepare_road_edge_segments(px, py, plens)
    segs_bvh = map_metric_features.prepare_road_edge_bvh_only(px, py, plens)
    assert segs_bvh.get("_bvh_only") is True and segs_bvh.get("_bvh_handle", -1) > 0

    A, R, T = 8, 4, 25
    cx = torch.from_numpy((base_x + rng.uniform(-20.0, 20.0, size=(A, R, T))).astype(np.float32))
    cy = torch.from_numpy((base_y + rng.uniform(-20.0, 25.0, size=(A, R, T))).astype(np.float32))
    heading = torch.from_numpy(rng.uniform(-np.pi, np.pi, size=(A, R, T)).astype(np.float32))
    length = torch.from_numpy(rng.uniform(2.0, 5.0, size=(A, R)).astype(np.float32))
    width = torch.from_numpy(rng.uniform(1.0, 2.2, size=(A, R)).astype(np.float32))
    valid = torch.from_numpy(rng.random(size=(A, R, T)) > 0.15)
    # Inject repeated stationary frames + NaN frame
    cx[0, :, 5:15] = cx[0, :, 4:5]
    cy[0, :, 5:15] = cy[0, :, 4:5]
    heading[0, :, 5:15] = heading[0, :, 4:5]
    cx[1, 0, 3] = float("nan")
    valid[1, 0, 3] = True

    old_nt = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        out_full_1t = map_metric_features.compute_distance_to_road_edge_precomputed(
            cx, cy, length, width, heading, valid, segs_full
        )
        out_bvh_1t = map_metric_features.compute_distance_to_road_edge_precomputed(
            cx, cy, length, width, heading, valid, segs_bvh
        )
        torch.set_num_threads(4)
        out_bvh_4t = map_metric_features.compute_distance_to_road_edge_precomputed(
            cx, cy, length, width, heading, valid, segs_bvh
        )
    finally:
        torch.set_num_threads(old_nt)

    assert torch.equal(torch.isnan(out_full_1t), torch.isnan(out_bvh_1t))
    fin = torch.isfinite(out_full_1t)
    assert torch.equal(out_full_1t[fin], out_bvh_1t[fin])
    assert torch.equal(torch.isnan(out_bvh_1t), torch.isnan(out_bvh_4t))
    assert torch.equal(out_bvh_1t[fin], out_bvh_4t[fin])

    # Empty polylines edge case
    empty_bvh = map_metric_features.prepare_road_edge_bvh_only(
        torch.empty(0, dtype=torch.float32),
        torch.empty(0, dtype=torch.float32),
        torch.empty(0, dtype=torch.int64),
    )
    assert empty_bvh["empty"] is True


def test_wosac_nearest_ttc_histogram_and_kinematics_adversarial():
    """Verify AVX2 nearest/TTC (R=1 & R=8, concentric/overlapping/NaN), histogram LL, and kinematics parity."""
    import pufferlib._C  # noqa: F401
    from pufferlib.ocean.benchmark import estimators, interaction_features, kinematic_features, metrics

    rng = np.random.default_rng(2027)
    old_nt = torch.get_num_threads()
    try:
        for R in (1, 8):
            A, T = 14, 18
            cx = torch.from_numpy(rng.uniform(-25.0, 25.0, size=(A, R, T)).astype(np.float32))
            cy = torch.from_numpy(rng.uniform(-25.0, 25.0, size=(A, R, T)).astype(np.float32))
            length = torch.from_numpy(rng.uniform(2.0, 5.5, size=(A, R)).astype(np.float32))
            width = torch.from_numpy(rng.uniform(1.0, 2.5, size=(A, R)).astype(np.float32))
            heading = torch.from_numpy(rng.uniform(-np.pi, np.pi, size=(A, R, T)).astype(np.float32))
            valid = torch.from_numpy(rng.random(size=(A, R, T)) > 0.1)
            # Concentric overlapping pair (sd < 0, d2 == 0) + NaN coordinate
            cx[1, 0, 5] = cx[0, 0, 5]
            cy[1, 0, 5] = cy[0, 0, 5]
            valid[0, 0, 5] = True
            valid[1, 0, 5] = True
            cx[2, 0, 7] = float("nan")
            valid[2, 0, 7] = True
            eval_mask = torch.zeros(A, dtype=torch.bool)
            eval_mask[[0, 1, 2, 5, 9, 13]] = True

            torch.set_num_threads(1)
            d_1t = interaction_features.compute_distance_to_nearest_object(
                cx, cy, length, width, heading, valid, eval_mask, corner_rounding_factor=0.7
            )
            t_1t = interaction_features.compute_time_to_collision(
                cx, cy, length, width, heading, valid, eval_mask, seconds_per_step=0.1
            )
            torch.set_num_threads(4)
            d_4t = interaction_features.compute_distance_to_nearest_object(
                cx, cy, length, width, heading, valid, eval_mask, corner_rounding_factor=0.7
            )
            t_4t = interaction_features.compute_time_to_collision(
                cx, cy, length, width, heading, valid, eval_mask, seconds_per_step=0.1
            )
            # Bit-exact 1t vs 4t
            assert torch.equal(torch.isnan(d_1t), torch.isnan(d_4t))
            assert torch.equal(d_1t[torch.isfinite(d_1t)], d_4t[torch.isfinite(d_4t)])
            assert torch.equal(torch.isnan(t_1t), torch.isnan(t_4t))
            assert torch.equal(t_1t[torch.isfinite(t_1t)], t_4t[torch.isfinite(t_4t)])

            # Parity vs true upstream float64 PyTorch oracle (compute_signed_distances.amin)
            d_ref = interaction_features.compute_signed_distances(
                cx.double(), cy.double(), length.double(), width.double(), heading.double(), valid, eval_mask, 0.7
            ).amin(dim=1).float()
            t_ref = interaction_features.compute_time_to_collision(
                cx.double(), cy.double(), length.double(), width.double(), heading.double(), valid, eval_mask, 0.1
            ).float()
            assert torch.equal(torch.isnan(d_1t), torch.isnan(d_ref))
            fin_d = torch.isfinite(d_1t)
            assert float((d_1t[fin_d] - d_ref[fin_d]).abs().max().item()) < 1e-4
            assert torch.equal(torch.isnan(t_1t), torch.isnan(t_ref))
            fin_t = torch.isfinite(t_1t)
            assert float((t_1t[fin_t] - t_ref[fin_t]).abs().max().item()) < 1e-4

        # Histogram LL: exact parity on bin edges, NaNs, all-NaN rows, min==max, num_bins=1/10/100, indep True/False
        for indep in (True, False):
            for nb, lo, hi in ((1, 0.0, 1.0), (10, -5.0, 40.0), (11, -0.628, 0.628), (100, 0.0, 25.0), (5, 2.0, 2.0)):
                A, R, T = 12, 16, 20
                edges = np.linspace(lo, hi, nb + 1)
                sim = rng.uniform(lo - 3.0, hi + 3.0, size=(A, R, T)).astype(np.float32)
                log = rng.uniform(lo - 3.0, hi + 3.0, size=(A, 1, T)).astype(np.float64)
                # Inject exact bin boundaries, NaNs, and an all-NaN agent row
                sim[0, : len(edges), 0] = edges[: min(len(edges), R)].astype(np.float32)
                log[0, 0, : min(len(edges), T)] = edges[: min(len(edges), T)]
                sim[1, :, :] = np.nan
                sim[2, 0, 3] = np.nan
                log[2, 0, 3] = np.nan

                got = estimators.log_likelihood_estimate_timeseries(log, sim, lo, hi, nb, 0.1, indep)
                if indep:
                    ref = estimators.histogram_estimate(log.reshape(A, T), sim.reshape(A, R * T), lo, hi, nb, 0.1)
                else:
                    ref = estimators.histogram_estimate(
                        log.reshape(A * T, 1), sim.transpose(0, 2, 1).reshape(A * T, R), lo, hi, nb, 0.1
                    ).reshape(A, T)
                assert got.dtype == np.float64 and got.shape == (A, T)
                assert float(np.max(np.abs(got - ref))) < 1e-12

        # Kinematic features: T in (1, 2, 3, 4, 5, 31) + angle wrap boundaries + NaNs
        for T in (1, 2, 3, 4, 5, 31):
            for dt in (np.float32, np.float64):
                x = rng.normal(0.0, 20.0, size=(6, 4, T)).astype(dt)
                y = rng.normal(0.0, 20.0, size=(6, 4, T)).astype(dt)
                h = rng.uniform(-3.0 * np.pi, 3.0 * np.pi, size=(6, 4, T)).astype(dt)
                if T >= 3:
                    h[0, 0, 0] = dt(-np.pi)
                    h[0, 0, 2] = dt(np.pi - 1e-6)
                    x[1, 0, 1] = dt(np.nan)
                got_k = metrics.compute_kinematic_features(x, y, h, seconds_per_step=0.1)
                dpos = kinematic_features.central_diff(np.stack([x, y], axis=0), pad_value=np.nan)
                ls_r = np.linalg.norm(dpos, ord=2, axis=0) / 0.1
                la_r = kinematic_features.central_diff(ls_r, pad_value=np.nan) / 0.1
                dhs_r = kinematic_features._wrap_angle(kinematic_features.central_diff(h, pad_value=np.nan) * 2) / 2
                dh_r = dhs_r / 0.1
                d2h_r = kinematic_features._wrap_angle(kinematic_features.central_diff(dhs_r, pad_value=np.nan) * 2) / 2 / 0.01
                for g_arr, r_arr in zip(got_k, (ls_r, la_r, dh_r, d2h_r)):
                    assert g_arr.dtype == np.float64 and g_arr.shape == r_arr.shape
                    assert np.array_equal(np.isnan(g_arr), np.isnan(r_arr))
                    fin = ~np.isnan(r_arr)
                    if fin.any():
                        assert float(np.max(np.abs(g_arr[fin] - r_arr[fin]))) < 1e-12
    finally:
        torch.set_num_threads(old_nt)


def test_womd_crc32c_protobuf_and_binary_reader_adversarial(tmp_path: Path):
    """Verify 3-way SSE4.2 CRC32C, C protobuf parser, TFRecord extractor, and C binary reader + adversarial errors."""
    import struct
    import sys

    womd_dir = str(Path(__file__).resolve().parents[1] / "data_utils" / "womd")
    if womd_dir not in sys.path:
        sys.path.insert(0, womd_dir)
    import tfrecord_reader as tr

    from pufferlib.ocean.drive.drive import save_map_binary
    from pufferlib.prediction import binary_reader as br

    # 1. CRC32C exact parity across 3-way SSE4.2 boundaries (3*256=768, 3*8192=24576)
    rng = np.random.default_rng(314)
    buf = rng.integers(0, 256, size=66000, dtype=np.uint8).tobytes()
    for n in (0, 1, 7, 8, 255, 767, 768, 769, 4096, 24575, 24576, 24577, 49152, 65536):
        assert tr.crc32c(buf[:n]) == tr._crc32c_python(buf[:n])

    # 2. Protobuf builder helpers for synthetic + adversarial Waymo Scenario messages
    def enc_varint(v: int) -> bytes:
        if v < 0:
            v += 1 << 64
        out = bytearray()
        while True:
            b = v & 0x7F
            v >>= 7
            if v:
                out.append(b | 0x80)
            else:
                out.append(b)
                return bytes(out)

    def enc_ld(fnum: int, payload: bytes) -> bytes:
        return enc_varint((fnum << 3) | 2) + enc_varint(len(payload)) + payload

    def enc_vi_field(fnum: int, val: int) -> bytes:
        return enc_varint((fnum << 3) | 0) + enc_varint(val)

    # Lane with >20 packed entries (heap growth), unpacked negative int64, and lane BEFORE id
    packed_entries = b"".join(enc_varint(i) for i in range(1, 25))
    lane_msg = enc_ld(9, packed_entries) + enc_vi_field(9, -42) + enc_vi_field(10, 99) + enc_ld(10, enc_varint(-1))
    mf_lane_first = enc_ld(3, lane_msg) + enc_vi_field(1, 1001)
    # Non-lane MapFeature (road_edge field 4) + skipped wire-1/wire-5 fields
    mf_other = enc_vi_field(1, 2002) + enc_ld(4, b"\x00\x01\x02") + bytes([(7 << 3) | 1]) + b"\x00" * 8 + bytes([(8 << 3) | 5]) + b"\x00" * 4
    scenario_bytes = enc_ld(5, b"sc_test_01") + enc_ld(8, mf_lane_first) + enc_ld(8, mf_other)

    c_sid, c_conn = tr.parse_scenario_connectivity(scenario_bytes)
    p_sid, p_conn = tr._parse_scenario_connectivity_python(scenario_bytes)
    assert c_sid == p_sid == "sc_test_01"
    assert c_conn == p_conn
    assert c_conn[1001]["entry_lanes"] == list(range(1, 25)) + [-42]
    assert c_conn[1001]["exit_lanes"] == [99, -1]

    # Write TFRecord and verify extract_connectivity_from_tfrecord
    def write_tfr(path: Path, payloads: list[bytes]):
        with open(path, "wb") as f:
            for pay in payloads:
                hdr = struct.pack("<Q", len(pay))
                f.write(hdr + struct.pack("<I", tr.masked_crc32c(hdr)) + pay + struct.pack("<I", tr.masked_crc32c(pay)))

    tfr_path = tmp_path / "valid.tfrecord"
    write_tfr(tfr_path, [scenario_bytes])
    assert tr.extract_connectivity_from_tfrecord(tfr_path) == {"sc_test_01": p_conn}

    # Adversarial malformed protobufs & corrupted TFRecords
    with pytest.raises(ValueError):
        tr.parse_scenario_connectivity(b"\x80")  # truncated varint
    with pytest.raises(ValueError):
        tr.parse_scenario_connectivity(enc_varint((5 << 3) | 2) + enc_varint(999) + b"abc")  # length overflow
    with pytest.raises(ValueError):
        tr.parse_scenario_connectivity(bytes([(1 << 3) | 3]))  # unsupported wire type 3
    with pytest.raises(UnicodeDecodeError):
        tr.parse_scenario_connectivity(enc_ld(5, b"\xff\xfe"))  # invalid UTF-8 scenario_id

    bad_crc_path = tmp_path / "bad_crc.tfrecord"
    raw_tfr = bytearray(tfr_path.read_bytes())
    raw_tfr[-1] ^= 0xFF
    bad_crc_path.write_bytes(bytes(raw_tfr))
    with pytest.raises(ValueError, match="CRC32C mismatch"):
        tr.extract_connectivity_from_tfrecord(bad_crc_path)

    trunc_tfr = tmp_path / "trunc.tfrecord"
    trunc_tfr.write_bytes(tfr_path.read_bytes()[:10])
    with pytest.raises(EOFError):
        tr.extract_connectivity_from_tfrecord(trunc_tfr)

    # 3. C binary_reader exact parity + writeable check + truncated error
    bin_path = tmp_path / "test_bin.bin"
    map_data = {
        "metadata": {"sdc_track_index": 0, "tracks_to_predict": [{"track_index": 0}]},
        "objects": [
            {
                "id": 7,
                "type": "vehicle",
                "position": [{"x": float(t), "y": float(t) * 0.5, "z": 0.1} for t in range(10)],
                "velocity": [{"x": 1.0, "y": 0.5, "z": 0.0} for _ in range(10)],
                "heading": [0.2] * 10,
                "valid": [1] * 10,
                "width": 2.0,
                "length": 4.5,
                "height": 1.5,
                "goalPosition": {"x": 9.0, "y": 4.5, "z": 0.1},
                "mark_as_expert": 1,
            }
        ],
        "roads": [
            {
                "id": 11,
                "type": "lane",
                "map_element_id": 2,
                "geometry": [{"x": 0.0, "y": 0.0, "z": 0.0}, {"x": 5.0, "y": 0.0, "z": 0.0}],
                "exit_lanes": [12, 13],
            },
            {
                "id": 12,
                "type": "lane",
                "map_element_id": 2,
                "geometry": [],
                "exit_lanes": [],
            },
        ],
    }
    save_map_binary(map_data, str(bin_path), unique_map_id=9, trajectory_length=10)
    d_c = br.read_binary_scenario(str(bin_path))
    d_py = br._read_binary_scenario_python(str(bin_path))
    assert d_c["sdc_track_index"] == d_py["sdc_track_index"]
    assert d_c["tracks_to_predict"] == d_py["tracks_to_predict"]
    assert len(d_c["objects"]) == len(d_py["objects"]) == 1
    assert len(d_c["roads"]) == len(d_py["roads"]) == 2
    for k, v1 in d_c["objects"][0].items():
        v2 = d_py["objects"][0][k]
        if isinstance(v1, np.ndarray):
            assert v1.dtype == v2.dtype and v1.shape == v2.shape and v1.flags.writeable
            assert np.array_equal(v1, v2)
        else:
            assert type(v1) is type(v2) and v1 == v2
    for r1, r2 in zip(d_c["roads"], d_py["roads"]):
        for k, v1 in r1.items():
            v2 = r2[k]
            if isinstance(v1, np.ndarray):
                assert v1.dtype == v2.dtype and v1.shape == v2.shape and v1.flags.writeable
                assert np.array_equal(v1, v2)
            else:
                assert type(v1) is type(v2) and v1 == v2

    trunc_bin = tmp_path / "trunc.bin"
    trunc_bin.write_bytes(bin_path.read_bytes()[:20])
    with pytest.raises(ValueError):
        br.read_binary_scenario(str(trunc_bin))


def test_zero_runtime_warnings_on_eval_and_wosac_pipeline(tmp_path: Path, monkeypatch):
    """Verify Evaluator (dummy/PDM) and WOSACEvaluator.compute_metrics emit zero RuntimeWarnings."""
    import warnings

    from pufferlib.evaluation.config import EvaluatorConfig
    from pufferlib.evaluation.evaluator import Evaluator
    from pufferlib.ocean.benchmark.evaluator import WOSACEvaluator
    from pufferlib.ocean.drive.drive import Drive, save_map_binary
    from pufferlib.planning import IDMPlanner, PDMConfig, PDMPlanner

    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True)
    t_len = 30
    map_data = {
        "metadata": {"sdc_track_index": 0, "tracks_to_predict": [{"track_index": 0}]},
        "objects": [
            {
                "id": 1,
                "type": "vehicle",
                "position": [{"x": float(t) * 0.5, "y": 0.0, "z": 0.0} for t in range(t_len)],
                "velocity": [{"x": 5.0, "y": 0.0, "z": 0.0} for _ in range(t_len)],
                "heading": [0.0] * t_len,
                "valid": [1] * t_len,
                "width": 2.0,
                "length": 4.5,
                "height": 1.6,
                "goalPosition": {"x": 20.0, "y": 0.0, "z": 0.0},
                "mark_as_expert": 0,
            },
            {
                "id": 2,
                "type": "vehicle",
                "position": [{"x": 25.0 + float(t) * 0.4, "y": 3.5, "z": 0.0} for t in range(t_len)],
                "velocity": [{"x": 4.0, "y": 0.0, "z": 0.0} for _ in range(t_len)],
                "heading": [0.0] * t_len,
                "valid": [1] * t_len,
                "width": 2.0,
                "length": 4.5,
                "height": 1.6,
                "goalPosition": {"x": 60.0, "y": 3.5, "z": 0.0},
                "mark_as_expert": 0,
            },
        ],
        "roads": [
            {
                "id": 100,
                "type": "lane",
                "map_element_id": 2,
                "geometry": [{"x": float(x), "y": 0.0, "z": 0.0} for x in range(-10, 80, 5)],
                "exit_lanes": [],
            },
            {
                "id": 101,
                "type": "road_edge",
                "map_element_id": 15,
                "geometry": [{"x": float(x), "y": 6.0, "z": 0.0} for x in range(-10, 80, 5)],
            },
            {
                "id": 102,
                "type": "road_edge",
                "map_element_id": 15,
                "geometry": [{"x": float(x), "y": -4.0, "z": 0.0} for x in range(-10, 80, 5)],
            },
        ],
    }
    save_map_binary(map_data, str(split_dir / "map_000000.bin"), unique_map_id=0, trajectory_length=t_len)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(tmp_path))

    lb = np.array([-1.0, -1.0], dtype=np.float32)
    ub = np.array([1.0, 1.0], dtype=np.float32)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        for ego_factory in (
            lambda env, _ac, _other, ego_i: IDMPlanner(
                env=env, agent_indices=[ego_i], horizon=1, action_lb=lb, action_ub=ub
            ),
            lambda env, _ac, other, ego_i: PDMPlanner(
                env=env,
                agent_idx=ego_i,
                action_lb=lb,
                action_ub=ub,
                config=PDMConfig(
                    horizon=10,
                    episode_length=t_len,
                    velocity_fractions=(0.5, 1.0),
                    lateral_offsets=(-0.5, 0.0, 0.5),
                ),
                other_planner=other,
            ),
        ):
            cfg = EvaluatorConfig(
                split="testing",
                num_maps=1,
                map_pool_size=1,
                episode_length=t_len,
                goal_behavior=3,
                viz=False,
                output_dir=str(tmp_path / "out"),
                env_reward_overrides={"num_maps": 1},
            )
            ev = Evaluator(
                config=cfg,
                ego_planner_factory=ego_factory,
                other_planner_factory=lambda env, _ac, ego_i: IDMPlanner(
                    env=env,
                    agent_indices=[i for i in range(env.num_agents) if i != ego_i],
                    horizon=1,
                    action_lb=lb,
                    action_ub=ub,
                ),
            )
            res = ev.run([0])
            assert res.get("total_maps") == 1 or len(ev.all_metrics) == 1

        env = Drive(
            data_root=str(tmp_path),
            split="testing",
            num_maps=1,
            num_agents=2,
            episode_length=t_len,
            init_steps=0,
            goal_behavior=3,
        )
        env.reset(seed=0)
        gt = env.get_ground_truth_trajectories()
        st = env.get_global_agent_state()
        re = env.get_road_edge_polylines()
        env.close()
        N, _, T = gt["x"].shape
        sim = {
            "x": np.broadcast_to(gt["x"], (N, 4, T)).copy(),
            "y": np.broadcast_to(gt["y"], (N, 4, T)).copy(),
            "z": np.broadcast_to(gt["z"], (N, 4, T)).copy(),
            "heading": np.broadcast_to(gt["heading"], (N, 4, T)).copy(),
            "id": np.broadcast_to(gt["id"][:, :, None], (N, 4, T)).copy(),
        }
        wev = WOSACEvaluator({"train": {"device": "cpu"}, "eval": {"wosac_num_rollouts": 4, "wosac_init_steps": 0}})
        agg = wev.compute_metrics(gt, sim, st, re, aggregate_results=True)
        assert np.isfinite(agg["realism_meta_score"])

    rt_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert len(rt_warns) == 0, f"Unexpected RuntimeWarnings: {[str(w.message) for w in rt_warns]}"


def test_drive_static_idm_others_soa_exact_parity(tmp_path: Path):
    """Verify static IDM traffic (idm_others=True) using PackedIdmSoA stays deterministic and exact."""
    from pufferlib.ocean.drive.drive import Drive, save_map_binary

    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True)
    t_len = 40
    # Four vehicles in a platoon along x-axis so IDM lead-vehicle detection is heavily exercised.
    objs = []
    for k, x0 in enumerate([0.0, 12.0, 24.0, 36.0]):
        objs.append(
            {
                "id": k + 1,
                "type": "vehicle",
                "position": [{"x": x0 + float(t) * 0.4, "y": 0.0, "z": 0.0} for t in range(t_len)],
                "velocity": [{"x": 4.0, "y": 0.0, "z": 0.0} for _ in range(t_len)],
                "heading": [0.0] * t_len,
                "valid": [1] * t_len,
                "width": 2.0,
                "length": 4.5,
                "height": 1.6,
                "goalPosition": {"x": x0 + 60.0, "y": 0.0, "z": 0.0},
                "mark_as_expert": 0,
            }
        )
    map_data = {
        "metadata": {"sdc_track_index": 0, "tracks_to_predict": [{"track_index": 0}]},
        "objects": objs,
        "roads": [
            {
                "id": 100,
                "type": "lane",
                "map_element_id": 2,
                "geometry": [{"x": float(x), "y": 0.0, "z": 0.0} for x in range(-10, 140, 2)],
                "exit_lanes": [],
            },
            {
                "id": 101,
                "type": "road_edge",
                "map_element_id": 15,
                "geometry": [{"x": float(x), "y": -4.0, "z": 0.0} for x in range(-10, 140, 2)],
            },
            {
                "id": 102,
                "type": "road_edge",
                "map_element_id": 15,
                "geometry": [{"x": float(x), "y": 4.0, "z": 0.0} for x in range(-10, 140, 2)],
            },
        ],
    }
    save_map_binary(map_data, str(split_dir / "map_000000.bin"), unique_map_id=0, trajectory_length=t_len)

    # Run twice from fresh reset and verify bit-exact determinism and finite, progressing motion.
    obs_runs = []
    pos_runs = []
    for _ in range(2):
        env = Drive(
            data_root=str(tmp_path),
            split="testing",
            num_maps=1,
            use_all_maps=True,
            control_mode="control_vehicles",
            init_mode="create_all_valid",
            init_steps=0,
            episode_length=t_len,
            goal_behavior=1,
            idm_others=True,
            action_type="continuous",
            dynamics_model="classic",
        )
        env.reset(seed=7)
        act = np.array([[0.3, 0.0]], dtype=np.float32)
        for _ in range(25):
            obs, rew, term, trunc, _ = env.step(act)
        st = env.get_global_agent_state()
        obs_runs.append(obs.copy())
        pos_runs.append((st["x"].copy(), st["y"].copy(), st["heading"].copy()))
        env.close()

    np.testing.assert_array_equal(obs_runs[0], obs_runs[1])
    for a, b in zip(pos_runs[0], pos_runs[1]):
        np.testing.assert_array_equal(a, b)
        assert np.all(np.isfinite(a))
    # All 4 vehicles should have advanced forward along +x without collapsing onto each other.
    xs = pos_runs[0][0]
    assert xs.shape[0] >= 1 and np.all(xs > 0.0)


def test_wosac_cpu_ops_shape_and_bounds_validation():
    """Major-1: Ensure WOSAC C++ CPU ops reject mismatched shapes / OOB indices cleanly without SIGSEGV."""
    import torch

    import pufferlib._C  # noqa: F401

    cx = torch.zeros((2, 3, 5), dtype=torch.float32)
    cy = torch.zeros((2, 3, 5), dtype=torch.float32)
    length = torch.full((2, 3, 5), 4.5, dtype=torch.float32)
    width = torch.full((2, 3, 5), 2.0, dtype=torch.float32)
    heading = torch.zeros((2, 3, 5), dtype=torch.float32)
    valid = torch.ones((2, 3, 5), dtype=torch.bool)

    px = torch.tensor([0.0, 10.0, 20.0], dtype=torch.float32)
    py = torch.tensor([5.0, 5.0, 5.0], dtype=torch.float32)
    pl = torch.tensor([3], dtype=torch.int64)
    bvh_h = int(torch.ops.pufferlib.prepare_road_edge_bvh_from_polylines_cpu(px, py, pl, 1e-3))

    # Mismatched center_y, heading, valid shapes on wosac_distance_to_road_edge_bvh_cpu
    bad_small = torch.zeros((1,), dtype=torch.float32)
    bad_valid = torch.ones((1,), dtype=torch.bool)
    for cy_t, h_t, v_t in [
        (bad_small, heading, valid),
        (cy, bad_small, valid),
        (cy, heading, bad_valid),
        (torch.zeros((2, 3, 4), dtype=torch.float32), heading, valid),
    ]:
        with pytest.raises(RuntimeError):
            torch.ops.pufferlib.wosac_distance_to_road_edge_bvh_cpu(
                cx, cy_t, length, width, h_t, v_t, px, py, pl, 1e-3, bvh_h
            )

    # Same shape checks on legacy wosac_distance_to_road_edge_cpu
    xy_s = torch.tensor([[0.0, 5.0]], dtype=torch.float32)
    ste = torch.tensor([[10.0, 0.0]], dtype=torch.float32)
    dot = torch.tensor([100.0], dtype=torch.float32)
    z_i64 = torch.tensor([0], dtype=torch.int64)
    f_b = torch.tensor([False], dtype=torch.bool)
    for cy_t, h_t, v_t in [
        (bad_small, heading, valid),
        (cy, bad_small, valid),
        (cy, heading, bad_valid),
    ]:
        with pytest.raises(RuntimeError):
            torch.ops.pufferlib.wosac_distance_to_road_edge_cpu(
                cx, cy_t, length, width, h_t, v_t,
                xy_s, ste, dot, z_i64, z_i64, f_b, f_b, f_b, f_b, -1
            )

    # Overflowing / negative polyline_lengths
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.prepare_road_edge_bvh_from_polylines_cpu(
            px, py, torch.tensor([2**62, 2**62], dtype=torch.int64), 1e-3
        )
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.prepare_road_edge_bvh_from_polylines_cpu(
            px, py, torch.tensor([-1], dtype=torch.int64), 1e-3
        )

    # eval_indices dim / OOB and length/width mismatch on nearest_object and TTC
    for op_call in (
        lambda ev, lw: torch.ops.pufferlib.wosac_distance_to_nearest_object_cpu(
            cx, cy, lw, width, heading, valid, ev, 0.1
        ),
        lambda ev, lw: torch.ops.pufferlib.wosac_time_to_collision_cpu(
            cx, cy, lw, width, heading, valid, ev, 0.1
        ),
    ):
        with pytest.raises(RuntimeError):
            op_call(torch.tensor([[0]], dtype=torch.int64), length)
        with pytest.raises(RuntimeError):
            op_call(torch.tensor([-1], dtype=torch.int64), length)
        with pytest.raises(RuntimeError):
            op_call(torch.tensor([2], dtype=torch.int64), length)
        with pytest.raises(RuntimeError):
            op_call(torch.tensor([0], dtype=torch.int64), torch.full((2, 2, 5), 4.5, dtype=torch.float32))


def test_smart_planner_map_cache_stat_invalidation_and_missing_map(tmp_path: Path):
    """Major-2: Verify SMARTPlanner._load_map invalidates on overwrite and clears state on missing map."""
    from types import SimpleNamespace

    import torch

    from pufferlib.ocean.drive.drive import save_map_binary
    from pufferlib.planning.smart import SMARTPlanner
    from pufferlib.prediction.map_tokenizer import load_map_codebook

    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True)

    def _make_map(road_y: float, extra_pts: int = 0) -> dict:
        pts = [{"x": float(x), "y": road_y, "z": 0.0} for x in range(0, 20 + extra_pts * 5, 5)]
        return {
            "metadata": {"sdc_track_index": 0, "tracks_to_predict": [{"track_index": 0}]},
            "objects": [
                {
                    "id": 1,
                    "type": "vehicle",
                    "position": [{"x": float(t), "y": 0.0, "z": 0.0} for t in range(10)],
                    "velocity": [{"x": 1.0, "y": 0.0, "z": 0.0} for _ in range(10)],
                    "heading": [0.0] * 10,
                    "valid": [1] * 10,
                    "width": 2.0,
                    "length": 4.5,
                    "height": 1.6,
                    "goalPosition": {"x": 20.0, "y": 0.0, "z": 0.0},
                    "mark_as_expert": 0,
                }
            ],
            "roads": [{"id": 100, "type": "lane", "map_element_id": 2, "geometry": pts, "exit_lanes": []}],
        }

    p0 = split_dir / "map_000000.bin"
    save_map_binary(_make_map(0.0, extra_pts=0), str(p0), unique_map_id=0, trajectory_length=10)

    planner = SMARTPlanner.__new__(SMARTPlanner)
    planner.env = SimpleNamespace(data_root=str(tmp_path), split="testing", map_ids=[0])
    planner.map_env_index = 0
    planner.map_codebook = load_map_codebook()
    planner.map_data = None
    planner._scenario_objects = None
    planner._map_loaded = False
    planner._loaded_bin_key = None

    planner._load_map()
    assert planner.map_data is not None and planner._scenario_objects is not None
    first_pos = planner.map_data["pt_token"]["position"].clone()

    # 1. Overwrite same path in place -> cache must invalidate and reload new geometry
    save_map_binary(_make_map(25.0, extra_pts=4), str(p0), unique_map_id=0, trajectory_length=10)
    planner._load_map()
    assert planner.map_data is not None
    second_pos = planner.map_data["pt_token"]["position"].clone()
    assert not torch.equal(first_pos, second_pos)

    # 2. Switch to missing map_id -> must clear stale map_data / _scenario_objects
    planner.env.map_ids = [1]
    planner._load_map()
    assert planner.map_data is None
    assert planner._scenario_objects is None
    assert planner._map_loaded is False

    # 3. Create the previously missing map at same path -> must load (no negative-cache lock)
    p1 = split_dir / "map_000001.bin"
    save_map_binary(_make_map(-10.0, extra_pts=2), str(p1), unique_map_id=1, trajectory_length=10)
    planner._load_map()
    assert planner.map_data is not None
    assert planner._scenario_objects is not None
    assert planner._map_loaded is True


def test_wosac_ttc_exact_long_dist_tie_breaking_parity(monkeypatch):
    """Major-3: Verify wosac_time_to_collision_cpu breaks equal long_dist ties by smallest agent index."""
    import torch

    import pufferlib._C  # noqa: F401
    from pufferlib.ocean.benchmark import interaction_features

    rng = np.random.default_rng(2026)
    T = 7
    N = 4
    R = 16
    dt = 0.1
    cx = torch.zeros((N, R, T), dtype=torch.float32)
    cy = torch.zeros((N, R, T), dtype=torch.float32)
    heading = torch.zeros((N, R, T), dtype=torch.float32)
    length = torch.full((N, R, T), 4.0, dtype=torch.float32)
    width = torch.full((N, R, T), 2.0, dtype=torch.float32)
    valid = torch.ones((N, R, T), dtype=torch.bool)

    t_grid = torch.arange(T, dtype=torch.float32)
    tie_count = 0
    for r in range(R):
        cx[0, r] = 10.0 * dt * t_grid
        # Use exact power-of-two / float32 angles where agent 1 and agent 2 yield bit-identical float32 long_dist
        # while having different yaw (hence different lower-bound lb ordering!)
        h1 = np.float32(0.5) if (r % 2 == 0) else np.float32(0.0)
        h2 = np.float32(0.0) if (r % 2 == 0) else np.float32(0.5)
        heading[1, r] = float(h1)
        heading[2, r] = float(h2)
        ex3 = np.float32(cx[0, r, 3].item())
        ehl = np.float32(2.0)
        off1 = np.float32(np.float32(2.0) * np.abs(np.cos(h1)) + np.float32(1.0) * np.abs(np.sin(h1)))
        off2 = np.float32(np.float32(2.0) * np.abs(np.cos(h2)) + np.float32(1.0) * np.abs(np.sin(h2)))
        # Solve x1_3 and x2_3 so (x - ex3) - ehl - off == 8.0f bit-for-bit in float32
        target_ld = np.float32(8.0)
        x1_3 = np.float32(np.float32(target_ld + off1) + ehl + ex3)
        x2_3 = np.float32(np.float32(target_ld + off2) + ehl + ex3)
        # Recompute actual float32 long_dist of agent 1 and set agent 2 (yaw=0 -> off2=2.0 exact) to match it bit-for-bit
        if h1 != 0.0:
            ld1 = np.float32(np.float32(x1_3 - ex3) - ehl) - off1
            x2_3 = np.float32(np.float32(ld1 + off2) + ehl + ex3)
        else:
            ld2 = np.float32(np.float32(x2_3 - ex3) - ehl) - off2
            x1_3 = np.float32(np.float32(ld2 + off1) + ehl + ex3)
        chk1 = np.float32(np.float32(x1_3 - ex3) - ehl) - off1
        chk2 = np.float32(np.float32(x2_3 - ex3) - ehl) - off2
        if chk1 == chk2:
            tie_count += 1
        # Distinct speeds so flipping tie winner changes TTC dramatically (~0.8s vs 5.0s)
        v1 = 0.0 if (r < R // 2) else 10.0
        v2 = 10.0 if (r < R // 2) else 0.0
        cx[1, r] = float(x1_3) + v1 * dt * (t_grid - 3.0)
        cx[2, r] = float(x2_3) + v2 * dt * (t_grid - 3.0)
        # Force exact float32 coordinate at t=3
        cx[1, r, 3] = float(x1_3)
        cx[2, r, 3] = float(x2_3)
        cy[1, r] = float(rng.uniform(-0.25, 0.25))
        cy[2, r] = float(rng.uniform(-0.25, 0.25))
        cx[3, r] = 100.0 + 2.0 * dt * t_grid

    assert tie_count == R, f"Expected all {R} rollouts to have exact float32 long_dist ties, got {tie_count}"
    ev = torch.tensor([0], dtype=torch.int64)
    got = torch.ops.pufferlib.wosac_time_to_collision_cpu(
        cx, cy, length, width, heading, valid, ev, dt
    )
    # Run exact pure-PyTorch float32 fallback by temporarily hiding the C++ op
    orig_op = torch.ops.pufferlib.wosac_time_to_collision_cpu
    monkeypatch.setattr(torch.ops.pufferlib, "wosac_time_to_collision_cpu", None)
    try:
        ref = interaction_features.compute_time_to_collision(
            center_x=cx,
            center_y=cy,
            length=length,
            width=width,
            heading=heading,
            valid=valid,
            evaluated_object_mask=torch.tensor([True, False, False, False]),
            seconds_per_step=dt,
        )
    finally:
        monkeypatch.setattr(torch.ops.pufferlib, "wosac_time_to_collision_cpu", orig_op)

    torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)


def test_drive_binding_eval_helpers_type_error_not_system_error(tmp_path: Path):
    """Major-4: Non-integer args to Drive binding eval helpers raise TypeError, never SystemError."""
    from pufferlib.ocean.drive import binding
    from pufferlib.ocean.drive.drive import Drive, save_map_binary

    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True)
    map_data = {
        "metadata": {"sdc_track_index": 0, "tracks_to_predict": [{"track_index": 0}]},
        "objects": [
            {
                "id": 1,
                "type": "vehicle",
                "position": [{"x": float(t), "y": 0.0, "z": 0.0} for t in range(10)],
                "velocity": [{"x": 1.0, "y": 0.0, "z": 0.0} for _ in range(10)],
                "heading": [0.0] * 10,
                "valid": [1] * 10,
                "width": 2.0,
                "length": 4.5,
                "height": 1.6,
                "goalPosition": {"x": 20.0, "y": 0.0, "z": 0.0},
                "mark_as_expert": 0,
            }
        ],
        "roads": [
            {
                "id": 100,
                "type": "lane",
                "map_element_id": 2,
                "geometry": [{"x": float(x), "y": 0.0, "z": 0.0} for x in range(0, 40, 5)],
                "exit_lanes": [],
            }
        ],
    }
    save_map_binary(map_data, str(split_dir / "map_000000.bin"), unique_map_id=0, trajectory_length=10)
    env = Drive(data_root=str(tmp_path), split="testing", num_maps=1, map_id=0, episode_length=10)
    try:
        h = env.c_envs
        spd_buf = np.zeros(4, dtype=np.float32)
        for fn, args in [
            (binding.vec_get_ego_goals_reached, (h, "not_an_int")),
            (binding.vec_get_active_agent_speeds, (h, "not_an_int", spd_buf)),
            (binding.vec_get_active_agent_indices, (h, "not_an_int")),
            (binding.vec_get_eval_step_snapshot, (h, "not_an_int", None)),
            (binding.vec_get_ego_collision_info, (h, "not_an_int")),
            (binding.vec_get_road_lanes, (h, "not_an_int")),
        ]:
            with pytest.raises(TypeError):
                fn(*args)
    finally:
        env.close()


def test_read_binary_scenario_c_oom_bomb_rejected(tmp_path: Path):
    """Major-5: Tiny corrupted .bin files with huge entity counts raise ValueError immediately."""
    import struct

    from pufferlib.prediction.binary_reader import read_binary_scenario

    # 16-byte header claiming 0x7FFFFFFF objects
    p_obj = tmp_path / "bomb_obj.bin"
    p_obj.write_bytes(struct.pack("<iiii", 0, 0, 0x7FFFFFFF, 0))
    with pytest.raises(ValueError):
        read_binary_scenario(str(p_obj))

    # 16-byte header claiming 0x7FFFFFFF roads
    p_road = tmp_path / "bomb_road.bin"
    p_road.write_bytes(struct.pack("<iiii", 0, 0, 0, 0x7FFFFFFF))
    with pytest.raises(ValueError):
        read_binary_scenario(str(p_road))

    # 16-byte header claiming 0x7FFFFFFF tracks_to_predict
    p_trk = tmp_path / "bomb_trk.bin"
    p_trk.write_bytes(struct.pack("<iiii", 0, 0x7FFFFFFF, 0, 0))
    with pytest.raises(ValueError):
        read_binary_scenario(str(p_trk))

    # Huge object array_size causing potential multiplication overflow
    p_arr = tmp_path / "bomb_arr.bin"
    p_arr.write_bytes(struct.pack("<iiiiiiii", 0, 0, 1, 0, 0, 1, 1, 0x3FFFFFFF) + b"\x00" * 64)
    with pytest.raises(ValueError):
        read_binary_scenario(str(p_arr))


def test_womd_protobuf_overlong_varint_rejected():
    """Major-6: Protobuf varints exceeding 10 bytes are rejected by both C and Python parsers."""
    import sys as _sys

    from pufferlib.ocean.drive import binding

    womd_dir = str(Path(__file__).resolve().parents[1] / "data_utils" / "womd")
    if womd_dir not in _sys.path:
        _sys.path.insert(0, womd_dir)
    import tfrecord_reader as tr

    overlong_11 = b"\x80" * 10 + b"\x01"
    overlong_12 = b"\xff" * 11 + b"\x00"

    # 1. Overlong top-level tag
    # 2. Overlong skipped wire_type=0 unknown field (field 2, wire_type 0 => tag 0x10)
    # 3. Overlong varint inside MapFeature field 1 (feature_id)
    mf_bad = b"\x08" + overlong_11
    scenario_bad_mf = bytes([0x42, len(mf_bad)]) + mf_bad
    for payload in (overlong_11, b"\x10" + overlong_11, b"\x10" + overlong_12, scenario_bad_mf):
        with pytest.raises(ValueError):
            binding.parse_scenario_connectivity_bytes(payload)
        with pytest.raises(ValueError):
            tr._parse_scenario_connectivity_python(payload)

    # Valid 10-byte negative int64 (-1) in MapFeature id + skipped field must still succeed
    neg1_10b = b"\xff" * 9 + b"\x01"
    mf_ok = b"\x08" + neg1_10b + b"\x1a\x00"  # id=-1, empty lane_center
    valid_payload = b"\x10" + neg1_10b + bytes([0x42, len(mf_ok)]) + mf_ok
    c_sid, c_conn = binding.parse_scenario_connectivity_bytes(valid_payload)
    py_sid, py_conn = tr._parse_scenario_connectivity_python(valid_payload)
    assert c_sid == py_sid == ""
    assert c_conn == py_conn == {-1: {"entry_lanes": [], "exit_lanes": []}}


def test_running_scalar_stats_and_collision_classifier_nonfinite_and_kinematic_mixed_dtype():
    """Minor-1, Minor-2, Minor-5: Non-finite stats/polylines and mixed-dtype kinematics match reference."""
    import math
    import warnings

    from pufferlib.evaluation.collision_classifier import (
        ROAD_LANE_TYPE,
        _nearest_lane_heading,
        ego_crossed_lane_divider,
        min_point_to_polyline_dist,
    )
    from pufferlib.evaluation.evaluator import _RunningScalarStats
    from pufferlib.evaluation.metrics import _safe_std
    from pufferlib.ocean.benchmark import kinematic_features
    from pufferlib.ocean.benchmark.metrics import compute_kinematic_features

    # Minor-1: _RunningScalarStats parity with numpy across NaN and +/-inf
    cases = [
        [float("nan")],
        [1.0, float("nan"), 2.0],
        [float("inf")],
        [float("-inf")],
        [2.0, float("inf")],
        [float("inf"), 2.0],
        [2.0, float("-inf")],
        [float("-inf"), 2.0],
        [float("inf"), float("-inf")],
        [2.0, float("inf"), float("-inf")],
        [1.0, 2.0, 3.0, 4.0],
    ]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        for vals in cases:
            acc = _RunningScalarStats()
            for v in vals:
                acc.add(v)
            got = acc.to_dict()
            arr = np.asarray(vals, dtype=np.float64)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                exp = {
                    "mean": float(np.mean(arr)),
                    "std": _safe_std(arr),
                    "min": float(np.min(arr)),
                    "max": float(np.max(arr)),
                }
            for k in ("mean", "std", "min", "max"):
                if math.isnan(exp[k]):
                    assert math.isnan(got[k]), (vals, k, got[k], exp[k])
                else:
                    assert got[k] == pytest.approx(exp[k], rel=1e-12, abs=1e-12), (vals, k, got[k], exp[k])

        # Minor-2: Single NaN vertex inside polyline ignored like scalar loop
        lane_nan_x = [0.0, 10.0, float("nan"), 20.0, 30.0]
        lane_nan_y = [0.0, 0.0, 0.0, 0.0, 0.0]
        assert min_point_to_polyline_dist(5.0, 1.0, lane_nan_x, lane_nan_y) == pytest.approx(1.0)
        entities = [
            {"type": ROAD_LANE_TYPE, "traj_x": lane_nan_x, "traj_y": lane_nan_y},
            {"type": ROAD_LANE_TYPE, "traj_x": [0.0, 10.0, 20.0], "traj_y": [2.0, 2.0, 2.0]},
        ]
        assert ego_crossed_lane_divider([(5.0, 1.0)], ego_width=2.0, entities=entities) is True
        h_lane = _nearest_lane_heading(5.0, 0.5, [entities[0]])
        assert h_lane is not None and h_lane == pytest.approx(0.0, abs=1e-12)

    rt_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert len(rt_warns) == 0, f"Unexpected RuntimeWarnings: {[str(w.message) for w in rt_warns]}"

    # Minor-5: Mixed-dtype compute_kinematic_features exact parity
    rng = np.random.default_rng(77)
    x64 = 1000.0 + np.cumsum(rng.normal(0.5, 0.2, size=(3, 4, 25)), axis=-1)
    y64 = -500.0 + np.cumsum(rng.normal(0.1, 0.2, size=(3, 4, 25)), axis=-1)
    h64 = np.linspace(-3.5, 3.5, 25)[None, None, :] + rng.normal(0.0, 0.1, size=(3, 4, 25))
    for dt_xy, dt_h in [
        (np.float32, np.float32),
        (np.float32, np.float64),
        (np.float64, np.float32),
        (np.float64, np.float64),
    ]:
        xa, ya, ha = x64.astype(dt_xy), y64.astype(dt_xy), h64.astype(dt_h)
        got_tuple = compute_kinematic_features(xa, ya, ha, seconds_per_step=0.1)
        dpos = kinematic_features.central_diff(np.stack([xa, ya], axis=0), pad_value=np.nan)
        exp_ls = np.linalg.norm(dpos, ord=2, axis=0) / 0.1
        exp_la = kinematic_features.central_diff(exp_ls, pad_value=np.nan) / 0.1
        exp_dhs = kinematic_features._wrap_angle(kinematic_features.central_diff(ha, pad_value=np.nan) * 2) / 2
        exp_dh = exp_dhs / 0.1
        exp_d2h = kinematic_features._wrap_angle(kinematic_features.central_diff(exp_dhs, pad_value=np.nan) * 2) / 2 / 0.01
        for got_arr, exp_arr in zip(got_tuple, (exp_ls, exp_la, exp_dh, exp_d2h)):
            np.testing.assert_allclose(got_arr, exp_arr, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_drive_move_dynamics_negative_zero_signbit_preserved(tmp_path: Path):
    """Minor-4: Zero-steering fast path preserves IEEE-754 -0.0f heading sign bit."""
    import math

    from pufferlib.ocean.drive.drive import Drive, save_map_binary

    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True)
    map_data = {
        "metadata": {"sdc_track_index": 0, "tracks_to_predict": [{"track_index": 0}]},
        "objects": [
            {
                "id": 1,
                "type": "vehicle",
                "position": [{"x": float(t), "y": 0.0, "z": 0.0} for t in range(10)],
                "velocity": [{"x": 5.0, "y": 0.0, "z": 0.0} for _ in range(10)],
                "heading": [-0.0] * 10,
                "valid": [1] * 10,
                "width": 2.0,
                "length": 4.5,
                "height": 1.6,
                "goalPosition": {"x": 50.0, "y": 0.0, "z": 0.0},
                "mark_as_expert": 0,
            }
        ],
        "roads": [
            {
                "id": 100,
                "type": "lane",
                "map_element_id": 2,
                "geometry": [{"x": float(x), "y": 0.0, "z": 0.0} for x in range(0, 60, 5)],
                "exit_lanes": [],
            }
        ],
    }
    save_map_binary(map_data, str(split_dir / "map_000000.bin"), unique_map_id=0, trajectory_length=10)
    env = Drive(
        data_root=str(tmp_path),
        split="testing",
        num_maps=1,
        map_id=0,
        episode_length=10,
        action_type="continuous",
        dynamics_model="classic",
    )
    try:
        env.reset(seed=0)
        act = np.array([[0.0, -0.0]], dtype=np.float32)
        env.step(act)
        st = env.get_global_agent_state()
        h_val = float(st["heading"][0])
        assert h_val == 0.0
        assert math.copysign(1.0, h_val) == -1.0, f"Expected -0.0 heading, got {h_val!r}"
    finally:
        env.close()


def test_drive_policies_sdpa_and_fused_road_encoder_parity():
    """Verify Drive policy SDPA (need_weights=False), direct type_embed indexing, and fused road encoding."""
    import copy
    from types import SimpleNamespace

    import gymnasium
    import torch.nn.functional as F

    from pufferlib.ocean.drive import binding
    from pufferlib.ocean.torch import (
        DriveConditionedPaper,
        DriveGameFormer,
        DriveGameFormerConditioned,
        DriveLatentWorldModel,
        DrivePaper,
        DriveTransformer,
        _encode_road_objects,
    )

    def _make_proxy(reward_conditioning: bool = False, dynamics_model: str = "classic"):
        ego_dim = 10 if dynamics_model == "jerk" else 7
        max_p, pf = 4, 6
        max_r, rf = 8, 7
        cre = binding.CREWARD_FEATURES if reward_conditioning else 0
        obs_dim = ego_dim + max_p * pf + max_r * rf + cre
        return SimpleNamespace(
            dynamics_model=dynamics_model,
            max_partner_objects=max_p,
            partner_features=pf,
            max_road_objects=max_r,
            road_features=rf,
            single_observation_space=gymnasium.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32),
            single_action_space=gymnasium.spaces.MultiDiscrete([12] if dynamics_model == "jerk" else [91]),
        )

    def _make_obs(proxy, batch_size: int = 3, seed: int = 0):
        gen = torch.Generator().manual_seed(seed)
        obs_dim = proxy.single_observation_space.shape[0]
        obs = torch.randn(batch_size, obs_dim, generator=gen, dtype=torch.float32)
        ego_dim = 10 if proxy.dynamics_model == "jerk" else 7
        p_end = ego_dim + proxy.max_partner_objects * proxy.partner_features
        r_end = p_end + proxy.max_road_objects * proxy.road_features
        road = obs[:, p_end:r_end].view(batch_size, proxy.max_road_objects, proxy.road_features)
        road[:, :, -1] = torch.randint(0, 7, (batch_size, proxy.max_road_objects), generator=gen).float()
        # Zero out one partner and one road slot to exercise padding masks
        partner = obs[:, ego_dim:p_end].view(batch_size, proxy.max_partner_objects, proxy.partner_features)
        partner[:, -1, :] = 0.0
        road[:, -1, :] = 0.0
        return obs

    # 1. Exact forward + backward parity of _encode_road_objects vs explicit F.one_hot + torch.cat
    torch.manual_seed(42)
    road_enc = torch.nn.Sequential(
        torch.nn.Linear(13, 32),
        torch.nn.LayerNorm(32),
        torch.nn.GELU(),
        torch.nn.Linear(32, 32),
    )
    road_enc_ref = copy.deepcopy(road_enc)
    road_in = torch.randn(4, 8, 7)
    road_in[:, :, -1] = torch.randint(0, 7, (4, 8)).float()

    y_fast = _encode_road_objects(road_enc, road_in, road_features=7)
    y_ref = road_enc_ref(
        torch.cat([road_in[:, :, :6], F.one_hot(road_in[:, :, 6].long(), num_classes=7)], dim=2)
    )
    torch.testing.assert_close(y_fast, y_ref, atol=1e-6, rtol=1e-6)
    y_fast.sum().backward()
    y_ref.sum().backward()
    for p_fast, p_ref in zip(road_enc.parameters(), road_enc_ref.parameters()):
        torch.testing.assert_close(p_fast.grad, p_ref.grad, atol=1e-5, rtol=1e-5)

    # 2. Forward + backward smoke and gradient sanity on all updated Drive policies
    specs = [
        (DriveTransformer, _make_proxy(), {"input_size": 32, "hidden_size": 32, "num_heads": 4}),
        (DriveGameFormer, _make_proxy(), {"input_size": 32, "hidden_size": 32, "num_heads": 4, "num_enc_layers": 1}),
        (
            DriveGameFormerConditioned,
            _make_proxy(reward_conditioning=True),
            {"input_size": 32, "hidden_size": 32, "num_heads": 4, "num_enc_layers": 1},
        ),
        (
            DriveConditionedPaper,
            _make_proxy(reward_conditioning=True, dynamics_model="jerk"),
            {"input_size": 32, "hidden_size": 64},
        ),
        (DrivePaper, _make_proxy(), {"input_size": 32, "hidden_size": 64}),
        (DriveLatentWorldModel, _make_proxy(), {"input_size": 32, "hidden_size": 32}),
    ]
    for cls, proxy, kwargs in specs:
        torch.manual_seed(7)
        policy = cls(proxy, **kwargs)
        obs = _make_obs(proxy, batch_size=3, seed=11)
        actions, value = policy(obs)
        logits = actions[0] if isinstance(actions, (list, tuple)) else actions
        loss = logits.sum() + value.sum()
        loss.backward()
        assert torch.isfinite(loss)
        if hasattr(policy, "type_embed"):
            assert policy.type_embed.weight.grad is not None
            assert torch.isfinite(policy.type_embed.weight.grad).all()
        if hasattr(policy, "road_encoder"):
            assert policy.road_encoder[0].weight.grad is not None
            assert torch.isfinite(policy.road_encoder[0].weight.grad).all()


def test_pytorch_216_optimizer_fused_fallback_and_checkpoints():
    """Verify fused-Adam CPU fallback, hyperparam preservation, and weights_only=True checkpoints."""
    from pufferlib.prediction.puffer_prediction import PufferPrediction
    from pufferlib.pufferl import _can_use_fused_adam

    # CPU params fall back safely (not CUDA)
    cpu_lin = torch.nn.Linear(8, 4)
    assert _can_use_fused_adam(list(cpu_lin.parameters())) is False
    assert _can_use_fused_adam([]) is False

    # PufferPrediction preserves AdamW defaults/config hyperparams and disables CUDA AMP on CPU
    tiny_model = torch.nn.Linear(8, 4)
    trainer = PufferPrediction(
        config={"train": {"learning_rate": 3e-4, "weight_decay": 0.01, "use_amp": "true", "max_epochs": 5}},
        model=tiny_model,
        train_loader=[],
        val_loader=[],
        device="cpu",
    )
    assert isinstance(trainer.optimizer, torch.optim.AdamW)
    pg = trainer.optimizer.param_groups[0]
    assert trainer.optimizer.defaults["lr"] == pytest.approx(3e-4)
    assert pg["initial_lr"] == pytest.approx(3e-4)
    assert pg["lr"] == pytest.approx(3e-4 / 5.0)  # step-0 linear warmup (warmup_epochs=5)
    assert pg["betas"] == (0.9, 0.999)
    assert pg["eps"] == pytest.approx(1e-8)
    assert pg["weight_decay"] == pytest.approx(0.01)
    assert pg["fused"] is None
    assert trainer._amp_device == "cpu"
    assert trainer._use_cuda_amp is False

    # Zero weight_decay path creates Adam with CPU fused fallback and exact defaults
    trainer_adam = PufferPrediction(
        config={"train": {"learning_rate": 1e-3, "weight_decay": 0.0, "warmup_epochs": 1, "max_epochs": 5}},
        model=torch.nn.Linear(8, 4),
        train_loader=[],
        val_loader=[],
        device="cpu",
    )
    assert isinstance(trainer_adam.optimizer, torch.optim.Adam)
    assert not isinstance(trainer_adam.optimizer, torch.optim.AdamW)
    assert trainer_adam.optimizer.defaults["lr"] == pytest.approx(1e-3)
    assert trainer_adam.optimizer.param_groups[0]["betas"] == (0.9, 0.999)
    assert trainer_adam.optimizer.param_groups[0]["eps"] == pytest.approx(1e-8)
    assert trainer_adam.optimizer.param_groups[0]["fused"] is None

    # Bundled repo checkpoints load cleanly under PyTorch 2.16 weights_only=True
    repo_root = Path(__file__).resolve().parent.parent
    for rel in (
        "weights/simple_ppo.pt",
        "weights/conditioned_ppo.pt",
        "weights/SMART_epoch_030.pt",
    ):
        ckpt_path = repo_root / rel
        if ckpt_path.exists():
            obj = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            assert isinstance(obj, dict) and len(obj) > 0




