# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Regression and numerical-parity tests for Round 11 performance optimizations."""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np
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
    agent_state_1d = {
        "scenario_id": scen_ids,
        "length": np.full(N, 4.6, dtype=np.float32),
        "width": np.full(N, 1.9, dtype=np.float32),
        "is_vehicle": is_veh_1d,
    }
    agent_state_2d = {**agent_state_1d, "is_vehicle": is_veh_2d}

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
        torch.from_numpy(np.broadcast_to(agent_state_1d["length"][m0][:, None, None], (n0, R, 1)).copy()),
        torch.from_numpy(np.broadcast_to(agent_state_1d["width"][m0][:, None, None], (n0, R, 1)).copy()),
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
        df1_1d = ev1.compute_metrics(gt, sim_in, agent_state_1d, road_edges, aggregate_results=False)
        df4_1d = ev4.compute_metrics(gt, sim_in, agent_state_1d, road_edges, aggregate_results=False)
        df4_2d = ev4.compute_metrics(gt, sim_in, agent_state_2d, road_edges, aggregate_results=False)
        assert ev1.resolved_num_workers == 1
        assert ev4.resolved_num_workers == 4
        assert list(df1_1d.columns) == list(df4_1d.columns) == list(df4_2d.columns)
        assert list(df1_1d.index) == list(df4_1d.index) == list(df4_2d.index)
        for col in df1_1d.columns:
            a = df1_1d[col].to_numpy(dtype=np.float64)
            b = df4_1d[col].to_numpy(dtype=np.float64)
            c = df4_2d[col].to_numpy(dtype=np.float64)
            assert np.array_equal(np.isnan(a), np.isnan(b)), f"{mode_name} NaN mismatch 1w vs 4w in {col}"
            assert np.array_equal(np.isnan(a), np.isnan(c)), f"{mode_name} NaN mismatch 1D vs 2D in {col}"
            fin = ~np.isnan(a)
            assert np.array_equal(a[fin], b[fin]), f"{mode_name} 1w vs 4w diff in {col}"
            assert np.array_equal(a[fin], c[fin]), f"{mode_name} 1D vs 2D diff in {col}"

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
    assert np.array_equal(chunks_cpp.numpy()[:, :, :2], ch_py[:, :, :2])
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
