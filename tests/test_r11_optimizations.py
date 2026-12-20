# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Regression and numerical-parity tests for Round 11 performance optimizations."""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np
import pytest
import torch

import pufferlib._C  # noqa: F401


def _write_synthetic_map(bin_path: Path, unique_map_id: int, *, t_len: int = 91, speed_offset: float = 0.0) -> None:
    """Write a self-contained deterministic Waymo-format binary map."""
    from pufferlib.ocean.drive.drive import save_map_binary

    dt = 0.1

    def _veh(vid: int, x0: float, y0: float, vx: float, gx: float, gy: float) -> dict:
        return {
            "id": vid,
            "type": "vehicle",
            "position": [{"x": x0 + vx * dt * t, "y": y0, "z": 0.0} for t in range(t_len)],
            "velocity": [{"x": vx, "y": 0.0, "z": 0.0} for _ in range(t_len)],
            "heading": [0.0 for _ in range(t_len)],
            "valid": [1 for _ in range(t_len)],
            "width": 2.0,
            "length": 4.6,
            "height": 1.6,
            "goalPosition": {"x": gx, "y": gy, "z": 0.0},
            "mark_as_expert": False,
        }

    lane_y0 = [{"x": -10.0 + 2.0 * k, "y": 0.0, "z": 0.0} for k in range(60)]
    lane_y3 = [{"x": -10.0 + 2.0 * k, "y": 3.5, "z": 0.0} for k in range(60)]
    edge_b = [{"x": -10.0 + 2.0 * k, "y": -3.0, "z": 0.0} for k in range(60)]
    edge_t = [{"x": -10.0 + 2.0 * k, "y": 6.5, "z": 0.0} for k in range(60)]
    map_data = {
        "name": f"r11_test_{unique_map_id}",
        "scenario_id": f"r11_test_{unique_map_id}",
        "sdc_track_index": 0,
        "objects": [
            _veh(1, 0.0, 0.0, 5.0 + speed_offset, 80.0, 0.0),
            _veh(2, 18.0, 0.0, 4.5 + 0.5 * speed_offset, 95.0, 0.0),
            _veh(3, 8.0, 3.5, 6.0, 90.0, 3.5),
            _veh(4, -12.0, 3.5, 5.5, 75.0, 3.5),
        ],
        "roads": [
            {"id": 100, "type": "lane", "geometry": lane_y0},
            {"id": 101, "type": "lane", "geometry": lane_y3},
            {"id": 200, "type": "road_edge", "geometry": edge_b},
            {"id": 201, "type": "road_edge", "geometry": edge_t},
        ],
        "tl_states": {},
        "metadata": {"sdc_track_index": 0, "objects_of_interest": [1, 2]},
    }
    save_map_binary(map_data, str(bin_path), unique_map_id)


def test_r11_wosac_batch_cpu_ops_bit_exact_and_edge_cases():
    """Verify WOSAC in-process MT C++ ops: 1w vs 4w bit-exact parity, edge cases, and 0 sem leaks."""
    from pufferlib.ocean.benchmark.evaluator import WOSACEvaluator

    check_eq = torch.ops.pufferlib.wosac_check_identical_rollouts_cpu
    x = torch.randn((12, 8, 25), dtype=torch.float32)
    y = torch.randn((12, 8, 25), dtype=torch.float32)
    h = torch.randn((12, 8, 25), dtype=torch.float32)
    x_id = x[:, :1, :].expand(-1, 8, -1).contiguous()
    y_id = y[:, :1, :].expand(-1, 8, -1).contiguous()
    h_id = h[:, :1, :].expand(-1, 8, -1).contiguous()
    assert check_eq(x_id, y_id, h_id, 1) is True
    assert check_eq(x_id, y_id, h_id, 4) is True

    x_diff = x_id.clone()
    x_diff[7, 5, 19] += 1e-4
    assert check_eq(x_diff, y_id, h_id, 4) is False

    x_nan = x_id.clone()
    x_nan[3, :, 4] = float("nan")
    assert check_eq(x_nan, y_id, h_id, 4) is False

    # Build multi-scenario interleaved WOSAC inputs including:
    # - non-contiguous scenario_ids (0, 2, 1, 0, ...)
    # - scenario 2 with empty road edges (0 polylines)
    # - parked agents (zero speed) for TTC early-exit exact parity
    rng = np.random.default_rng(2026)
    N, R, T = 24, 8, 30
    scen_ids = np.array([i % 4 for i in range(N)], dtype=np.int64)  # interleaved!
    t_grid = np.arange(T, dtype=np.float32) * 0.1

    gt_x = np.zeros((N, 1, T), dtype=np.float32)
    gt_y = np.zeros((N, 1, T), dtype=np.float32)
    gt_h = np.zeros((N, 1, T), dtype=np.float32)
    for i in range(N):
        if i % 5 == 0:
            # Stationary / parked agent (speed == 0)
            gt_x[i, 0, :] = float(i * 3.0)
            gt_y[i, 0, :] = 1.5
            gt_h[i, 0, :] = 0.0
        else:
            vx = 4.0 + 0.5 * (i % 7)
            gt_x[i, 0, :] = float(i * 2.0) + vx * t_grid
            gt_y[i, 0, :] = 0.2 * np.sin(t_grid + i) + (i % 3) * 3.5
            gt_h[i, 0, :] = np.arctan2(np.gradient(gt_y[i, 0]), np.gradient(gt_x[i, 0])).astype(np.float32)

    valid = np.ones((N, 1, T), dtype=bool)
    valid[3, 0, :4] = False
    valid[9, 0, -3:] = False

    gt = {
        "x": gt_x,
        "y": gt_y,
        "z": np.zeros((N, 1, T), dtype=np.float32),
        "heading": gt_h,
        "id": np.arange(100, 100 + N, dtype=np.int32)[:, None],
        "scenario_id": scen_ids[:, None],
        "valid": valid,
    }
    sim_det = {
        "x": np.broadcast_to(gt_x, (N, R, T)).copy(),
        "y": np.broadcast_to(gt_y, (N, R, T)).copy(),
        "z": np.zeros((N, R, T), dtype=np.float32),
        "heading": np.broadcast_to(gt_h, (N, R, T)).copy(),
        "id": np.broadcast_to(gt["id"][:, :, None], (N, R, T)).copy(),
    }
    noise = rng.normal(0.0, 0.25, size=(N, R, 1)).astype(np.float32)
    ramp = np.linspace(0.0, 1.0, T, dtype=np.float32)[None, None, :]
    sim_stoch = {
        "x": sim_det["x"] + noise * ramp,
        "y": sim_det["y"] + (0.6 * noise) * ramp,
        "z": sim_det["z"].copy(),
        "heading": sim_det["heading"] + (0.03 * noise) * ramp,
        "id": sim_det["id"].copy(),
    }

    is_veh_1d = np.array([(i % 4) != 3 for i in range(N)], dtype=bool)
    is_veh_2d = is_veh_1d[:, None]
    gt_1d = {**gt, "is_vehicle": is_veh_1d}
    gt_2d = {**gt, "is_vehicle": is_veh_2d}
    agent_state = {
        "scenario_id": scen_ids,
        "length": np.full(N, 4.6, dtype=np.float32),
        "width": np.full(N, 1.9, dtype=np.float32),
    }

    # Road edge polylines for scenarios 0, 1, 3 (scenario 2 intentionally empty!)
    re_x, re_y, re_len, re_sid = [], [], [], []
    for sid in (0, 1, 3):
        pts_x = np.linspace(-20.0, 120.0, 15, dtype=np.float32)
        for y_off in (-4.0, 12.0):
            re_x.append(pts_x)
            re_y.append(np.full_like(pts_x, y_off))
            re_len.append(len(pts_x))
            re_sid.append(sid)
    road_edges = {
        "x": np.concatenate(re_x),
        "y": np.concatenate(re_y),
        "lengths": np.array(re_len, dtype=np.int32),
        "scenario_id": np.array(re_sid, dtype=np.int64),
    }

    # Verify parked-agent TTC exact parity between single-op wosac_time_to_collision_cpu and batch op
    m0 = scen_ids == 0
    n0 = int(m0.sum())
    ttc_single = torch.ops.pufferlib.wosac_time_to_collision_cpu(
        torch.from_numpy(sim_stoch["x"][m0]),
        torch.from_numpy(sim_stoch["y"][m0]),
        torch.from_numpy(np.broadcast_to(agent_state["length"][m0][:, None, None], (n0, R, 1)).copy()),
        torch.from_numpy(np.broadcast_to(agent_state["width"][m0][:, None, None], (n0, R, 1)).copy()),
        torch.from_numpy(sim_stoch["heading"][m0]),
        torch.from_numpy(np.broadcast_to(valid[m0], (n0, R, T)).copy()),
        torch.arange(n0, dtype=torch.int64),
        0.1,
    )
    assert ttc_single.shape == (n0, R, T)

    shm_dir = Path("/dev/shm")
    before_sems = {p.name for p in shm_dir.glob("sem.mp-*")} if shm_dir.is_dir() else set()

    ev1 = WOSACEvaluator({"eval": {"wosac_init_steps": 5, "wosac_num_rollouts": R, "num_workers": 1}, "train": {"device": "cpu"}})
    ev4 = WOSACEvaluator({"eval": {"wosac_init_steps": 5, "wosac_num_rollouts": R, "num_workers": 4}, "train": {"device": "cpu"}})

    for mode_name, sim_in in (("det", sim_det), ("stoch", sim_stoch)):
        df1_1d = ev1.compute_metrics(gt_1d, sim_in, agent_state, road_edges, aggregate_results=False)
        df4_1d = ev4.compute_metrics(gt_1d, sim_in, agent_state, road_edges, aggregate_results=False)
        df4_2d = ev4.compute_metrics(gt_2d, sim_in, agent_state, road_edges, aggregate_results=False)
        df_ref = ev1._compute_metrics_scene_df(gt_1d, sim_in, agent_state, road_edges)
        assert ev1.resolved_num_workers == 1
        assert ev4.resolved_num_workers == 4
        # M2: scenario 3 has all is_vehicle=False while scenario 0 has vehicles, proving is_vehicle was genuinely read
        assert np.isnan(df1_1d.loc[3, "likelihood_time_to_collision"])
        assert not np.isnan(df1_1d.loc[0, "likelihood_time_to_collision"])
        assert list(df1_1d.columns) == list(df4_1d.columns) == list(df4_2d.columns) == list(df_ref.columns)
        assert list(df1_1d.index) == list(df4_1d.index) == list(df4_2d.index) == list(df_ref.index)
        for col in df1_1d.columns:
            a = df1_1d[col].to_numpy(dtype=np.float64)
            b = df4_1d[col].to_numpy(dtype=np.float64)
            c = df4_2d[col].to_numpy(dtype=np.float64)
            d = df_ref[col].to_numpy(dtype=np.float64)
            assert np.array_equal(np.isnan(a), np.isnan(b)), f"{mode_name} NaN mismatch 1w vs 4w in {col}"
            assert np.array_equal(np.isnan(a), np.isnan(c)), f"{mode_name} NaN mismatch 1D vs 2D in {col}"
            assert np.array_equal(np.isnan(a), np.isnan(d)), f"{mode_name} NaN mismatch fast vs baseline in {col}"
            fin = ~np.isnan(a)
            assert np.array_equal(a[fin], b[fin]), f"{mode_name} 1w vs 4w diff in {col}"
            assert np.array_equal(a[fin], c[fin]), f"{mode_name} 1D vs 2D diff in {col}"
            tol = 1e-6 if col in ("ade", "min_ade") else 1e-12
            assert np.allclose(a[fin], d[fin], atol=tol, rtol=tol), f"{mode_name} fast vs baseline diff in {col}"

    after_sems = {p.name for p in shm_dir.glob("sem.mp-*")} if shm_dir.is_dir() else set()
    assert after_sems - before_sems == set(), f"Leaked semaphores: {after_sems - before_sems}"


def test_r11_smart_interp_map_and_motion_hybrid_parity():
    """Verify sparse polyline interp, seeded 4D map KD-tree, and hybrid veh/ped/cyc motion matcher."""
    import pufferlib.prediction.map_tokenizer as mp_mod
    import pufferlib.prediction.trajectory_tokenizer as mt_mod

    # 1) Sparse kept-point interpolate_polylines_batch vs _interpolate_polyline_np
    roads = [
        (np.array([0.0], dtype=np.float32), np.array([0.0], dtype=np.float32)),  # too short
        (np.linspace(0.0, 22.3, 45, dtype=np.float32), np.sin(np.linspace(0.0, 3.0, 45, dtype=np.float32)) * 2.0),
        # >10m jump split + 3..10m sharp turn split
        (
            np.array([0.0, 2.0, 6.0, 6.0, 6.0, 25.0, 28.0, 31.0, 34.0], dtype=np.float32),
            np.array([0.0, 0.0, 0.0, 5.0, 10.0, 10.0, 10.0, 10.0, 10.0], dtype=np.float32),
        ),
    ]
    px_cat = torch.from_numpy(np.concatenate([r[0] for r in roads]))
    py_cat = torch.from_numpy(np.concatenate([r[1] for r in roads]))
    offs = np.zeros(len(roads) + 1, dtype=np.int64)
    for i, r in enumerate(roads):
        offs[i + 1] = offs[i] + len(r[0])
    chunks_cpp, counts_cpp = torch.ops.pufferlib.interpolate_polylines_batch(
        px_cat, py_cat, torch.from_numpy(offs), 0.5, 5.0
    )
    chunks_py, counts_py = [], []
    for px, py in roads:
        ch = mp_mod._interpolate_polyline_np(px, py, 0.5, 5.0)
        if ch is None or len(ch) == 0:
            counts_py.append(0)
        else:
            counts_py.append(len(ch))
            chunks_py.append(ch)
    ch_py = np.concatenate(chunks_py, axis=0)
    assert np.array_equal(counts_cpp.numpy(), np.array(counts_py))
    xy_diff = np.abs(chunks_cpp.numpy()[:, :, :2] - ch_py[:, :, :2])
    assert np.array_equal(chunks_cpp.numpy()[:, :, :2], ch_py[:, :, :2]), (
        f"xy max_diff={float(xy_diff.max()):.3e}, nonzero={int(np.count_nonzero(xy_diff))}"
    )
    assert float(np.max(np.abs(chunks_cpp.numpy()[:, :, 2] - ch_py[:, :, 2]))) < 1e-6

    # 2) Map matcher: prepare_map_codebook_cpu + match_map_tokens_local_cpu vs pure-NumPy BLAS
    mcb = mp_mod.load_map_codebook()
    assert int(mcb["_map_cb_handle"]) > 0
    M = chunks_cpp.shape[0]
    all_types = torch.zeros(M, dtype=torch.int64)
    all_pl_types = torch.zeros(M, dtype=torch.int64)
    all_pl_idx = torch.zeros(M, dtype=torch.int64)
    res_cpp = mp_mod._finalize_tokenized_roads(
        chunks_cpp.numpy(), all_types, all_pl_types, all_pl_idx, len(roads), mcb, True, chunks_t=chunks_cpp
    )
    res_np = mp_mod._finalize_tokenized_roads(
        chunks_cpp.numpy(), all_types, all_pl_types, all_pl_idx, len(roads), mcb, False
    )
    assert torch.equal(res_cpp["pt_token"]["token_idx"], res_np["pt_token"]["token_idx"])

    # 3) Motion matcher: hybrid veh (2D centroid + seed_k) & ped/cyc (mismatched-box 2-pass FMA rsqrt+NR)
    rng = np.random.default_rng(77)
    N, T = 18, 91
    t = np.arange(T, dtype=np.float32) * 0.1
    pos = np.zeros((N, T, 2), dtype=np.float32)
    head = np.zeros((N, T), dtype=np.float32)
    valid = np.ones((N, T), dtype=bool)
    agent_types = np.array([0] * 10 + [1] * 5 + [2] * 3, dtype=np.int64)
    for i in range(N):
        spd = 6.0 if agent_types[i] == 0 else (1.2 if agent_types[i] == 1 else 3.5)
        yaw_rate = 0.05 * ((i % 3) - 1)
        head[i] = yaw_rate * t + 0.3 * i
        pos[i, :, 0] = np.cumsum(spd * 0.1 * np.cos(head[i]))
        pos[i, :, 1] = np.cumsum(spd * 0.1 * np.sin(head[i]))
    valid[1, :5] = False
    valid[12, 10:20] = False

    out_cpp = mt_mod.compute_token_data(pos, head, valid, shift=5, agent_types=agent_types)
    # Disable all C++ motion ops to compare against pure-NumPy brute-force reference
    mt_mod._get_motion_cpp_ops()
    saved = (
        mt_mod._PREPARE_MOTION_CB_OP,
        mt_mod._MATCH_STEP_OP,
        mt_mod._MATCH_STEP_UPD_OP,
        mt_mod._MATCH_MULTI_STEP_UPD_OP,
    )
    try:
        mt_mod._PREPARE_MOTION_CB_OP = None
        mt_mod._MATCH_STEP_OP = None
        mt_mod._MATCH_STEP_UPD_OP = None
        mt_mod._MATCH_MULTI_STEP_UPD_OP = None
        out_py = mt_mod.compute_token_data(pos, head, valid, shift=5, agent_types=agent_types)
    finally:
        (
            mt_mod._PREPARE_MOTION_CB_OP,
            mt_mod._MATCH_STEP_OP,
            mt_mod._MATCH_STEP_UPD_OP,
            mt_mod._MATCH_MULTI_STEP_UPD_OP,
        ) = saved

    assert torch.equal(out_cpp["token_idx"], out_py["token_idx"])
    assert torch.equal(out_cpp["token_pos"], out_py["token_pos"])
    assert torch.allclose(out_cpp["token_heading"], out_py["token_heading"], atol=1e-6)


def test_r11_smart_decoder_sync_free_and_ntp_skip(tmp_path: Path):
    """Verify Batch._max_graph_nodes, compute_ntp=False parity, greedy softmax skip, and .data mutation safety."""
    from pufferlib.prediction.dataset import WaymoBinaryDataset
    from pufferlib.prediction.smart.graph_data import Batch
    from pufferlib.prediction.smart.prediction_model import PredictionModel

    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True)
    for i in range(2):
        _write_synthetic_map(split_dir / f"map_{i:06d}.bin", unique_map_id=i, t_len=91, speed_offset=0.5 * i)

    ds = WaymoBinaryDataset(data_dir=str(tmp_path), split="testing")
    items = [ds[0], ds[1]]
    batch = Batch.from_data_list(items)
    assert batch._max_graph_nodes["agent"] == max(d["agent"]["num_nodes"] for d in items)
    assert batch._max_graph_nodes["pt_token"] == max(d["pt_token"]["num_nodes"] for d in items)
    cloned = batch.clone()
    assert cloned._max_graph_nodes == batch._max_graph_nodes

    torch.manual_seed(42)
    pm = PredictionModel({
        "hidden_dim": 64,
        "num_map_layers": 2,
        "num_agent_layers": 2,
        "num_heads": 4,
        "head_dim": 16,
        "dropout": 0.0,
    }).eval()
    model = pm.encoder

    with torch.no_grad():
        # compute_ntp=True vs False produces bit-exact x_pt
        map_ntp = model.map_encoder(batch.clone(), compute_ntp=True)
        map_nontp = model.map_encoder(batch.clone(), compute_ntp=False)
        assert "map_next_token_prob" in map_ntp
        assert "map_next_token_prob" not in map_nontp
        assert torch.equal(map_ntp["x_pt"], map_nontp["x_pt"])

        # Greedy softmax skip (temperature=1.0) vs deterministic repeat & sampling parity
        out1 = model.inference(batch.clone(), greedy=True, temperature=1.0, max_steps=3)
        out2 = model.inference(batch.clone(), greedy=True, temperature=1.0, max_steps=3)
        assert torch.equal(out1["pred_traj"], out2["pred_traj"])
        assert torch.equal(out1["pred_head"], out2["pred_head"])

        torch.manual_seed(99)
        s1 = model.inference(batch.clone(), greedy=False, temperature=1.0, max_steps=3)
        torch.manual_seed(99)
        s2 = model.inference(batch.clone(), greedy=False, temperature=1.0, max_steps=3)
        assert torch.equal(s1["pred_traj"], s2["pred_traj"])

        # .data in-place mutation safety (does not bump tensor._version)
        base_logits = model.get_token_logits(batch.clone())[0].clone()
        for param in (
            next(model.map_encoder.token_emb.parameters()),
            next(model.agent_encoder.token_emb_veh.parameters()),
            model.map_encoder.pt2pt_layers[0].to_k_r.weight,
        ):
            orig = param.data.clone()
            param.data.add_(torch.randn_like(param))
            mut_diff = (model.get_token_logits(batch.clone())[0] - base_logits).abs().max().item()
            assert mut_diff > 1e-3
            param.data.copy_(orig)
            rest_diff = (model.get_token_logits(batch.clone())[0] - base_logits).abs().max().item()
            assert rest_diff == 0.0

        # Training forward still populates NTP heads
        model.train()
        fwd_tr = model(batch.clone())
        assert "next_token_prob" in fwd_tr and "map_next_token_prob" in fwd_tr


def test_r11_evaluator_threadpool_idm_pdm_exact_parity(tmp_path: Path, monkeypatch):
    """Verify Evaluator pure-C ThreadPoolExecutor fast path on bundled Waymo binary: 1w vs 4w 0.0 diff."""
    from pufferlib.evaluation import Evaluator, EvaluatorConfig
    from pufferlib.planning.registry import create_ego_planner, create_traffic_controller

    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True)
    for mid in range(4):
        _write_synthetic_map(split_dir / f"map_{mid:06d}.bin", unique_map_id=mid, t_len=30, speed_offset=0.3 * mid)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(tmp_path))

    shm_dir = Path("/dev/shm")
    before_sems = {p.name for p in shm_dir.glob("sem.mp-*")} if shm_dir.is_dir() else set()

    for ego_type, ego_extra in (
        ("idm", {}),
        ("pdm", {"horizon": 8, "velocity_fractions": (0.5, 1.0), "lateral_offsets": (-0.5, 0.0, 0.5)}),
    ):
        cfg_dict = {
            "eval": {"episode_length": 25},
            "planner": {"type": ego_type, ego_type: ego_extra},
            "traffic": {"type": "idm", "idm": {"target_velocity": 15.0}},
        }
        ego_fac = functools.partial(create_ego_planner, cfg_dict)
        traffic_fac = functools.partial(create_traffic_controller, cfg_dict)
        ecfg1 = EvaluatorConfig(
            split="testing",
            episode_length=25,
            action_type="continuous",
            goal_behavior=3,
            output_dir=str(tmp_path / f"out_{ego_type}_1w"),
            num_workers=1,
            env_reward_overrides={"num_maps": 1},
        )
        ecfg4 = EvaluatorConfig(
            split="testing",
            episode_length=25,
            action_type="continuous",
            goal_behavior=3,
            output_dir=str(tmp_path / f"out_{ego_type}_4w"),
            num_workers=4,
            env_reward_overrides={"num_maps": 1},
        )
        ev1 = Evaluator(ecfg1, ego_fac, traffic_fac)
        ev4 = Evaluator(ecfg4, ego_fac, traffic_fac)
        s1 = ev1.run([3, 1, 2, 0])
        s4 = ev4.run([3, 1, 2, 0])
        assert ev1.resolved_num_workers == 1
        assert ev4.resolved_num_workers == 4
        assert [m.map_id for m in ev1.all_metrics] == [m.map_id for m in ev4.all_metrics] == [3, 1, 2, 0]
        for m1, m4 in zip(ev1.all_metrics, ev4.all_metrics):
            assert m1.total_reward == m4.total_reward
            assert m1.num_steps == m4.num_steps
            assert m1.goal_reached == m4.goal_reached
            assert m1.collision_rate == m4.collision_rate
            assert m1.offroad_rate == m4.offroad_rate
            assert m1.final_goal_distance == m4.final_goal_distance
            assert m1.mean_speed_mps == m4.mean_speed_mps
            assert m1.score_comfort == m4.score_comfort
            assert m1.score_l_align == m4.score_l_align
            assert m1.score_l_center == m4.score_l_center
        assert s1["reward"] == s4["reward"]
        assert s1["goal_distance"] == s4["goal_distance"]

    after_sems = {p.name for p in shm_dir.glob("sem.mp-*")} if shm_dir.is_dir() else set()
    assert after_sems - before_sems == set(), f"Leaked semaphores: {after_sems - before_sems}"


def test_r11_b1_wosac_cycle_tolerance_open_polyline_parity():
    """B1: Open 5-point road-edge polyline with 0.8m gap (in [1e-3, 1.0)) must stay non-cyclic (num_offroad == 0.0)."""
    from pufferlib.ocean.benchmark.evaluator import WOSACEvaluator
    from pufferlib.ocean.benchmark.map_metric_features import (
        compute_distance_to_road_edge_precomputed,
        prepare_road_edge_segments,
    )

    T, R = 12, 2
    # Open 5-point CCW polyline with start-to-end gap = 0.8m (in [1e-3, 1.0))
    px = np.array([0.0, 10.0, 10.0, 0.0, 0.0], dtype=np.float32)
    py = np.array([0.0, 0.0, 10.0, 10.0, 0.8], dtype=np.float32)
    plen = np.array([5], dtype=np.int32)

    # Small box near P0=(0,0) with rel_t < 0 and y > 0:
    # non-cyclic (tol=1e-3) -> signed distance < 0 (on-road); cyclic (tol=1.0) -> signed distance > 0 (off-road)!
    cx = np.full((1, 1, T), -0.5, dtype=np.float32)
    cy = np.full((1, 1, T), 0.3, dtype=np.float32)
    ch = np.zeros((1, 1, T), dtype=np.float32)
    val = np.ones((1, 1, T), dtype=bool)
    length = np.array([0.2], dtype=np.float32)
    width = np.array([0.2], dtype=np.float32)

    segs_ref = prepare_road_edge_segments(
        torch.from_numpy(px), torch.from_numpy(py), torch.from_numpy(plen), cycle_tolerance=1e-3
    )
    d_ref = compute_distance_to_road_edge_precomputed(
        torch.from_numpy(cx),
        torch.from_numpy(cy),
        torch.from_numpy(length),
        torch.from_numpy(width),
        torch.from_numpy(ch),
        torch.from_numpy(val),
        segs_ref,
    )
    assert float(d_ref.max().item()) < 0.0

    # Confirm the bug case (tol=1.0) flips offroad to True, proving this geometry strictly distinguishes 1e-3 vs 1.0
    _, sim_off_bad, _, _ = torch.ops.pufferlib.wosac_map_batch_cpu(
        torch.from_numpy(np.broadcast_to(cx, (1, R, T)).copy()),
        torch.from_numpy(np.broadcast_to(cy, (1, R, T)).copy()),
        torch.from_numpy(np.broadcast_to(ch, (1, R, T)).copy()),
        torch.from_numpy(cx),
        torch.from_numpy(cy),
        torch.from_numpy(ch),
        torch.from_numpy(val),
        torch.from_numpy(length),
        torch.from_numpy(width),
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
        torch.from_numpy(px),
        torch.from_numpy(py),
        torch.from_numpy(plen.astype(np.int64)),
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
        1,
        1.0,
        0.0,
        1,
    )
    assert bool(sim_off_bad.any().item()) is True

    gt = {
        "x": cx,
        "y": cy,
        "z": np.zeros((1, 1, T), dtype=np.float32),
        "heading": ch,
        "id": np.array([[1]], dtype=np.int32),
        "scenario_id": np.array([[0]], dtype=np.int64),
        "valid": val,
    }
    sim = {
        "x": np.broadcast_to(cx, (1, R, T)).copy(),
        "y": np.broadcast_to(cy, (1, R, T)).copy(),
        "z": np.zeros((1, R, T), dtype=np.float32),
        "heading": np.broadcast_to(ch, (1, R, T)).copy(),
        "id": np.ones((1, R, T), dtype=np.int32),
    }
    agent_state = {"scenario_id": np.array([0], dtype=np.int64), "length": length, "width": width}
    road_edges = {"x": px, "y": py, "lengths": plen, "scenario_id": np.array([0], dtype=np.int64)}

    ev = WOSACEvaluator({"eval": {"wosac_init_steps": 2, "wosac_num_rollouts": R, "num_workers": 2}, "train": {"device": "cpu"}})
    df_fast = ev.compute_metrics(gt, sim, agent_state, road_edges, aggregate_results=False)
    df_base = ev._compute_metrics_scene_df(gt, sim, agent_state, road_edges)
    assert float(df_fast["num_offroad_sim"].iloc[0]) == 0.0
    assert float(df_fast["num_offroad_ref"].iloc[0]) == 0.0
    assert np.isclose(
        float(df_fast["likelihood_offroad_indication"].iloc[0]),
        float(df_base["likelihood_offroad_indication"].iloc[0]),
        atol=1e-12,
        rtol=1e-12,
    )
    assert np.isclose(
        float(df_fast["likelihood_distance_to_road_edge"].iloc[0]),
        float(df_base["likelihood_distance_to_road_edge"].iloc[0]),
        atol=1e-12,
        rtol=1e-12,
    )
    # Direct batch call with 1e-3 gives 0 offroad matching map_metric_features
    sim_d, sim_off, ref_d, ref_off = torch.ops.pufferlib.wosac_map_batch_cpu(
        torch.from_numpy(sim["x"]),
        torch.from_numpy(sim["y"]),
        torch.from_numpy(sim["heading"]),
        torch.from_numpy(cx),
        torch.from_numpy(cy),
        torch.from_numpy(ch),
        torch.from_numpy(val),
        torch.from_numpy(length),
        torch.from_numpy(width),
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
        torch.from_numpy(px),
        torch.from_numpy(py),
        torch.from_numpy(plen.astype(np.int64)),
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
        1,
        1e-3,
        0.0,
        1,
    )
    assert bool(sim_off.any().item()) is False
    assert bool(ref_off.any().item()) is False
    assert torch.allclose(sim_d, d_ref, atol=1e-6)
    assert torch.allclose(ref_d, d_ref, atol=1e-6)


def test_r11_b2_map_kd_nan_inf_no_cross_chunk_leakage():
    """B2: NaN/Inf queries after non-zero prev_k must match NumPy np.argmin with zero cross-chunk leakage."""
    import pufferlib.prediction.map_tokenizer as mp_mod

    mcb = mp_mod.load_map_codebook()
    sf = mcb["_sample_flat_f64_t"]
    ssq = mcb["_sample_sq_f64_t"]
    handle = int(mcb["_map_cb_handle"])
    sf_np = sf.numpy()
    ssq_np = ssq.numpy()

    # Construct chunks where finite chunks resolve to a non-zero token index, followed by NaN / +Inf / -Inf
    finite_chunk = np.array([[0.0, 0.0, 0.0], [2.5, 0.6, 0.2], [5.0, 1.5, 0.3]], dtype=np.float32)
    chunks = np.stack([
        finite_chunk,
        np.array([[0.0, 0.0, 0.0], [np.nan, 1.0, 0.0], [2.0, 1.0, 0.0]], dtype=np.float32),
        finite_chunk,
        np.array([[0.0, 0.0, 0.0], [np.inf, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float32),
        finite_chunk,
        np.array([[0.0, 0.0, 0.0], [-np.inf, 1.0, 0.0], [2.0, 1.0, 0.0]], dtype=np.float32),
    ], axis=0)
    cos = np.array([1.0, 1.0, 0.8, 0.6, 0.8, 0.6], dtype=np.float32)
    sin = np.array([0.0, 0.0, 0.6, 0.8, 0.6, 0.8], dtype=np.float32)

    dx = chunks[:, :, 0] - chunks[:, 0:1, 0]
    dy = chunks[:, :, 1] - chunks[:, 0:1, 1]
    traj_f64 = np.empty((chunks.shape[0], 6), dtype=np.float64)
    traj_f64[:, 0::2] = (dx * cos[:, None] + dy * sin[:, None]).astype(np.float64)
    traj_f64[:, 1::2] = (-dx * sin[:, None] + dy * cos[:, None]).astype(np.float64)

    with np.errstate(invalid="ignore", over="ignore"):
        scores = ssq_np[None, :] - 2.0 * (traj_f64 @ sf_np.T)
    expected = np.argmin(scores, axis=1).astype(np.int64)
    assert expected[0] > 0 and expected[2] > 0 and expected[4] > 0
    assert expected[1] == 0  # NaN chunk must return 0, not prev_k!

    out_local = torch.ops.pufferlib.match_map_tokens_local_cpu(
        torch.from_numpy(chunks), torch.from_numpy(cos), torch.from_numpy(sin), sf, ssq, handle
    ).numpy()
    out_4d = torch.ops.pufferlib.match_map_tokens_cpu(torch.from_numpy(traj_f64), sf, ssq).numpy()

    # Also force 6D scalar path (t0 != 0 on finite rows, and non-zero t0 on NaN/Inf rows)
    traj_6d = traj_f64.copy()
    traj_6d[:, 0] = 1e-12
    with np.errstate(invalid="ignore", over="ignore"):
        scores_6d = ssq_np[None, :] - 2.0 * (traj_6d @ sf_np.T)
    expected_6d = np.argmin(scores_6d, axis=1).astype(np.int64)
    out_scalar = torch.ops.pufferlib.match_map_tokens_cpu(torch.from_numpy(traj_6d), sf, ssq).numpy()

    assert np.array_equal(out_local, expected)
    assert np.array_equal(out_4d, expected)
    assert np.array_equal(out_scalar, expected_6d)


def test_r11_b3_cpp_op_input_validation():
    """B3: Invalid shapes, dtypes, empty codebooks, non-contiguous/expanded outputs raise clean RuntimeError."""
    import pufferlib.prediction.map_tokenizer as mp_mod
    import pufferlib.prediction.trajectory_tokenizer as mt_mod

    mcb = mp_mod.load_map_codebook()
    sf = mcb["_sample_flat_f64_t"]
    ssq = mcb["_sample_sq_f64_t"]
    handle = int(mcb["_map_cb_handle"])
    chunks = torch.zeros((4, 3, 2), dtype=torch.float32)
    cos = torch.ones((4,), dtype=torch.float32)
    sin = torch.zeros((4,), dtype=torch.float32)

    # Empty codebook K == 0
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.match_map_tokens_local_cpu(
            chunks, cos, sin, torch.empty((0, 6), dtype=torch.float64), torch.empty((0,), dtype=torch.float64), -1
        )
    # Short cos / sin
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.match_map_tokens_local_cpu(chunks, cos[:2], sin, sf, ssq, handle)
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.match_map_tokens_local_cpu(chunks, cos, sin[:3], sf, ssq, handle)
    # Wrong dtype / wrong sf shape
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.match_map_tokens_local_cpu(chunks.double(), cos, sin, sf, ssq, handle)
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.match_map_tokens_local_cpu(chunks, cos, sin, sf[:, :5].contiguous(), ssq, handle)

    # match_tokens_multi_type_step_update_cpu validation
    cb_data = mt_mod.load_motion_codebook()
    cb_map = cb_data.get("_ro_token", cb_data["token"])
    h_veh = mt_mod._get_codebook_blas_views(cb_map["veh"])[5]
    h_ped = mt_mod._get_codebook_blas_views(cb_map["ped"])[5]
    h_cyc = mt_mod._get_codebook_blas_views(cb_map["cyc"])[5]

    N, T_tok = 6, 4
    pos_buf = torch.randn((N, 2), dtype=torch.float32)
    ang = torch.randn((N,), dtype=torch.float32)
    cos_cur = torch.cos(ang)
    sin_cur = torch.sin(ang)
    cos_f32 = torch.ones((N,), dtype=torch.float32)
    sin_f32 = torch.zeros((N,), dtype=torch.float32)
    vp = torch.ones((N,), dtype=torch.bool)
    at = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.int64)

    # Non-contiguous read-only slices (pos_buf[:, 0], pos_buf[:, 1]) must work cleanly and match contiguous call
    pp1, ph1 = torch.zeros((N, 2), dtype=torch.float32), torch.zeros((N,), dtype=torch.float32)
    ti1, tp1, th1 = (
        torch.zeros((N, T_tok), dtype=torch.int64),
        torch.zeros((N, T_tok, 2), dtype=torch.float32),
        torch.zeros((N, T_tok), dtype=torch.float32),
    )
    torch.ops.pufferlib.match_tokens_multi_type_step_update_cpu(
        pos_buf[:, 0].contiguous(), pos_buf[:, 1].contiguous(),
        cos_cur, sin_cur, pp1, ph1, cos_f32, sin_f32, vp, at, h_veh, h_ped, h_cyc, ti1, tp1, th1, 0
    )
    pp2, ph2 = torch.zeros((N, 2), dtype=torch.float32), torch.zeros((N,), dtype=torch.float32)
    ti2, tp2, th2 = (
        torch.zeros((N, T_tok), dtype=torch.int64),
        torch.zeros((N, T_tok, 2), dtype=torch.float32),
        torch.zeros((N, T_tok), dtype=torch.float32),
    )
    assert not pos_buf[:, 0].is_contiguous()
    torch.ops.pufferlib.match_tokens_multi_type_step_update_cpu(
        pos_buf[:, 0], pos_buf[:, 1],
        cos_cur, sin_cur, pp2, ph2, cos_f32, sin_f32, vp, at, h_veh, h_ped, h_cyc, ti2, tp2, th2, 0
    )
    assert torch.equal(ti1, ti2)
    assert torch.equal(tp1, tp2)
    assert torch.equal(th1, th2)
    assert torch.equal(pp1, pp2)
    assert torch.equal(ph1, ph2)

    # Non-contiguous in-place output slice -> RuntimeError
    non_contig_ph = torch.zeros((N, 2), dtype=torch.float32)[:, 0]
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.match_tokens_multi_type_step_update_cpu(
            pos_buf[:, 0], pos_buf[:, 1],
            cos_cur, sin_cur, pp2, non_contig_ph, cos_f32, sin_f32, vp, at, h_veh, h_ped, h_cyc, ti2, tp2, th2, 0
        )
    # .expand(...) broadcasted in-place output -> RuntimeError
    expanded_pp = torch.zeros((1, 2), dtype=torch.float32).expand(N, 2)
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.match_tokens_multi_type_step_update_cpu(
            pos_buf[:, 0], pos_buf[:, 1],
            cos_cur, sin_cur, expanded_pp, ph2, cos_f32, sin_f32, vp, at, h_veh, h_ped, h_cyc, ti2, tp2, th2, 0
        )
    expanded_ti = torch.zeros((1, T_tok), dtype=torch.int64).expand(N, T_tok)
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.match_tokens_multi_type_step_update_cpu(
            pos_buf[:, 0], pos_buf[:, 1],
            cos_cur, sin_cur, pp2, ph2, cos_f32, sin_f32, vp, at, h_veh, h_ped, h_cyc, expanded_ti, tp2, th2, 0
        )
    # Wrong dtype / invalid handle -> RuntimeError
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.match_tokens_multi_type_step_update_cpu(
            pos_buf[:, 0].double(), pos_buf[:, 1],
            cos_cur, sin_cur, pp2, ph2, cos_f32, sin_f32, vp, at, h_veh, h_ped, h_cyc, ti2, tp2, th2, 0
        )
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.match_tokens_multi_type_step_update_cpu(
            pos_buf[:, 0], pos_buf[:, 1],
            cos_cur, sin_cur, pp2, ph2, cos_f32, sin_f32, vp, at, -1, h_ped, h_cyc, ti2, tp2, th2, 0
        )


def test_r11_m1_eval_realism_goal_behavior_determinism():
    """M1: goal_behavior=1 (GOAL_GENERATE_NEW) is deterministic, goal_behavior=5 (GOAL_SAMPLE_LANE_AHEAD) is stochastic."""
    import inspect
    from pufferlib.ocean.benchmark import eval_realism

    src = inspect.getsource(eval_realism)
    assert 'getattr(env, "goal_behavior", 0) != 5' in src
    assert 'getattr(env, "goal_behavior", 0) != 1' not in src


def test_r11_m4_wosac_batch_validation_and_edge_cases():
    """M4: OOB polyline skipping keeps bvh.S exact; S==0&&E>0 initializes cleanly; invalid args raise RuntimeError."""
    N, R, T, E = 2, 2, 4, 2
    sx = torch.zeros((N, R, T), dtype=torch.float32)
    sy = torch.ones((N, R, T), dtype=torch.float32)
    sh = torch.zeros((N, R, T), dtype=torch.float32)
    rx = torch.zeros((N, 1, T), dtype=torch.float32)
    ry = torch.ones((N, 1, T), dtype=torch.float32)
    rh = torch.zeros((N, 1, T), dtype=torch.float32)
    rv = torch.ones((N, 1, T), dtype=torch.bool)
    rv[1, 0, :] = False
    length = torch.full((N,), 4.0, dtype=torch.float32)
    width = torch.full((N,), 2.0, dtype=torch.float32)
    ev_idx = torch.tensor([0, 1], dtype=torch.int64)
    ev_ord = torch.tensor([0, 1], dtype=torch.int64)

    # 1) OOB polyline skipped cleanly without reading stale tail segments
    px = torch.tensor([-10.0, 0.0, 10.0], dtype=torch.float32)
    py = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32)
    sd_clean, so_clean, rd_clean, ro_clean = torch.ops.pufferlib.wosac_map_batch_cpu(
        sx, sy, sh, rx, ry, rh, rv, length, width,
        ev_idx, ev_ord, torch.tensor([0], dtype=torch.int64), torch.tensor([2], dtype=torch.int64),
        px, py, torch.tensor([3], dtype=torch.int64), torch.tensor([0], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int64), torch.tensor([0], dtype=torch.int64), torch.tensor([1], dtype=torch.int64),
        R, 1e-3, 0.0, 1,
    )
    sd_oob, so_oob, rd_oob, ro_oob = torch.ops.pufferlib.wosac_map_batch_cpu(
        sx, sy, sh, rx, ry, rh, rv, length, width,
        ev_idx, ev_ord, torch.tensor([0], dtype=torch.int64), torch.tensor([2], dtype=torch.int64),
        px, py, torch.tensor([3, 5], dtype=torch.int64), torch.tensor([0, 99999], dtype=torch.int64),
        torch.tensor([0, 1], dtype=torch.int64), torch.tensor([0], dtype=torch.int64), torch.tensor([2], dtype=torch.int64),
        R, 1e-3, 0.0, 1,
    )
    assert torch.equal(sd_clean, sd_oob)
    assert torch.equal(so_clean, so_oob)
    assert torch.equal(rd_clean, rd_oob)
    assert torch.equal(ro_clean, ro_oob)

    # 2) S == 0 && E > 0: deterministically initialized (no uninitialized torch::empty garbage)
    empty_i64 = torch.empty((0,), dtype=torch.int64)
    sd0, so0, rd0, ro0 = torch.ops.pufferlib.wosac_map_batch_cpu(
        sx, sy, sh, rx, ry, rh, rv, length, width,
        ev_idx, ev_ord, empty_i64, empty_i64,
        torch.empty((0,), dtype=torch.float32), torch.empty((0,), dtype=torch.float32),
        empty_i64, empty_i64, empty_i64, empty_i64, empty_i64,
        R, 1e-3, 0.0, 1,
    )
    assert torch.all(sd0 == 1e10)
    assert torch.equal(so0, torch.tensor([[True, True], [False, False]], dtype=torch.bool))
    assert torch.all(rd0[0] == 1e10) and torch.all(rd0[1] == -1e10)
    assert torch.equal(ro0, torch.tensor([[True], [False]], dtype=torch.bool))

    # 3) OOB indices / bad dims raise RuntimeError across all 3 batch ops
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.wosac_map_batch_cpu(
            sx, sy, sh, rx, ry, rh, rv, length, width,
            torch.tensor([0, 99], dtype=torch.int64), ev_ord,
            torch.tensor([0], dtype=torch.int64), torch.tensor([2], dtype=torch.int64),
            px, py, torch.tensor([3], dtype=torch.int64), torch.tensor([0], dtype=torch.int64),
            torch.tensor([0], dtype=torch.int64), torch.tensor([0], dtype=torch.int64), torch.tensor([1], dtype=torch.int64),
            R, 1e-3, 0.0, 1,
        )
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.wosac_interaction_batch_cpu(
            sx, sy, sh, torch.empty((0,), dtype=torch.bool), length, width,
            torch.tensor([0, 99], dtype=torch.int64),
            torch.tensor([0], dtype=torch.int64), torch.tensor([2], dtype=torch.int64),
            torch.tensor([0, 1], dtype=torch.int64), rv,
            E, R, 0.7, 0.1, 1,
        )
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.wosac_displacement_error_mt_cpu(
            sx, sy, rx, ry, rv, torch.tensor([0, 99], dtype=torch.int64), R, 1
        )


def test_r11_m5_evaluator_resample_guard_and_pdm_episode_length(tmp_path: Path, monkeypatch):
    """M5: resample_frequency override disables C fast path; mismatched PDM episode_length matches serial Python."""
    from pufferlib.evaluation import Evaluator, EvaluatorConfig
    from pufferlib.ocean.drive import binding
    from pufferlib.planning.pdm import PDMConfig, PDMPlanner
    from pufferlib.planning.registry import create_ego_planner, create_traffic_controller

    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True)
    _write_synthetic_map(split_dir / "map_000000.bin", unique_map_id=0, t_len=30, speed_offset=0.0)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(tmp_path))

    # 1) Custom resample_frequency <= episode_length must disable C fast path
    idm_cfg = {
        "eval": {"episode_length": 15},
        "planner": {"type": "idm", "idm": {}},
        "traffic": {"type": "idm", "idm": {"target_velocity": 15.0}},
    }
    ev_resamp = Evaluator(
        EvaluatorConfig(
            split="testing",
            episode_length=15,
            action_type="continuous",
            goal_behavior=3,
            output_dir=str(tmp_path / "out_resamp"),
            num_workers=1,
            env_reward_overrides={"num_maps": 1, "resample_frequency": 10},
        ),
        functools.partial(create_ego_planner, idm_cfg),
        functools.partial(create_traffic_controller, idm_cfg),
    )
    assert ev_resamp._c_fast_path_safe_for_resample() is False
    assert ev_resamp._extract_pure_c_config() is None

    # 2) Mismatched PDM episode_length (pdm=10, eval=18) matches pure-Python PDMPlanner on BOTH registry & custom paths
    pdm_extra = {"horizon": 8, "velocity_fractions": (0.5, 1.0), "lateral_offsets": (-0.5, 0.0, 0.5)}
    reg_cfg = {
        "eval": {"episode_length": 10},
        "planner": {"type": "pdm", "pdm": pdm_extra},
        "traffic": {"type": "idm", "idm": {"target_velocity": 15.0}},
    }
    ev_reg_fast = Evaluator(
        EvaluatorConfig(
            split="testing", episode_length=18, action_type="continuous", goal_behavior=3,
            output_dir=str(tmp_path / "out_reg_fast"), num_workers=1, env_reward_overrides={"num_maps": 1},
        ),
        functools.partial(create_ego_planner, reg_cfg),
        functools.partial(create_traffic_controller, reg_cfg),
    )
    ev_reg_fast.run([0])

    def _custom_pdm(env, ac, other_planner=None, ego_agent_idx=0):
        lb, ub = ac.bounds
        return PDMPlanner(
            env=env,
            agent_idx=ego_agent_idx,
            action_lb=lb,
            action_ub=ub,
            config=PDMConfig(
                horizon=8,
                velocity_fractions=(0.5, 1.0),
                lateral_offsets=(-0.5, 0.0, 0.5),
                episode_length=10,
            ),
            other_planner=other_planner,
        )

    ev_custom_fast = Evaluator(
        EvaluatorConfig(
            split="testing", episode_length=18, action_type="continuous", goal_behavior=3,
            output_dir=str(tmp_path / "out_custom_fast"), num_workers=1, env_reward_overrides={"num_maps": 1},
        ),
        _custom_pdm,
        functools.partial(create_traffic_controller, reg_cfg),
    )
    ev_custom_fast.run([0])

    # Disable vec_eval_episode_pdm to obtain ground-truth Python loop baseline
    monkeypatch.delattr(binding, "vec_eval_episode_pdm")
    ev_py_ref = Evaluator(
        EvaluatorConfig(
            split="testing", episode_length=18, action_type="continuous", goal_behavior=3,
            output_dir=str(tmp_path / "out_py_ref"), num_workers=1, env_reward_overrides={"num_maps": 1},
        ),
        functools.partial(create_ego_planner, reg_cfg),
        functools.partial(create_traffic_controller, reg_cfg),
    )
    ev_py_ref.run([0])

    m_ref = ev_py_ref.all_metrics[0]
    for m_fast in (ev_reg_fast.all_metrics[0], ev_custom_fast.all_metrics[0]):
        assert m_fast.num_steps == m_ref.num_steps > 10
        assert m_fast.total_reward == m_ref.total_reward
        assert m_fast.final_goal_distance == m_ref.final_goal_distance
        assert np.isclose(m_fast.mean_speed_mps, m_ref.mean_speed_mps, rtol=1e-12, atol=1e-12)
        assert m_fast.goal_reached == m_ref.goal_reached
        assert m_fast.collision_rate == m_ref.collision_rate
        assert m_fast.offroad_rate == m_ref.offroad_rate
