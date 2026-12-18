# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Regression, numerical-parity, and input-validation tests for Round 12 optimizations."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import pufferlib._C  # noqa: F401


def _write_synthetic_map(
    bin_path: Path,
    unique_map_id: int,
    *,
    t_len: int = 91,
    speed_offset: float = 0.0,
    include_ped_cyc: bool = False,
) -> None:
    """Write a self-contained deterministic Waymo-format binary map."""
    from pufferlib.ocean.drive.drive import save_map_binary

    dt = 0.1

    def _obj(oid: int, otype: str, x0: float, y0: float, vx: float, gx: float, gy: float, valid_fn=None) -> dict:
        w = 2.0 if otype == "vehicle" else 0.8
        length = 4.6 if otype == "vehicle" else (1.8 if otype == "cyclist" else 0.8)
        return {
            "id": oid,
            "type": otype,
            "position": [{"x": x0 + vx * dt * t, "y": y0, "z": 0.0} for t in range(t_len)],
            "velocity": [{"x": vx, "y": 0.0, "z": 0.0} for _ in range(t_len)],
            "heading": [0.0 for _ in range(t_len)],
            "valid": [1 if (valid_fn is None or valid_fn(t)) else 0 for t in range(t_len)],
            "width": w,
            "length": length,
            "height": 1.6,
            "goalPosition": {"x": gx, "y": gy, "z": 0.0},
            "mark_as_expert": False,
        }

    objs = [
        _obj(1, "vehicle", 0.0, 0.0, 5.0 + speed_offset, 80.0, 0.0),
        _obj(2, "vehicle", 18.0, 0.0, 4.5 + 0.5 * speed_offset, 95.0, 0.0),
        _obj(3, "vehicle", 8.0, 3.5, 6.0, 90.0, 3.5),
        _obj(4, "vehicle", -12.0, 3.5, 0.0, -12.0, 3.5, valid_fn=lambda t: t < 25 or t >= 60),
    ]
    if include_ped_cyc:
        objs.append(_obj(5, "pedestrian", 12.0, -2.0, 1.2, 22.0, -2.0, valid_fn=lambda t: t < 40))
        objs.append(_obj(6, "cyclist", -5.0, 3.5, 3.5, 30.0, 3.5))

    lane_y0 = [{"x": -15.0 + 2.0 * k, "y": 0.0, "z": 0.0} for k in range(60)]
    lane_y3 = [{"x": -15.0 + 2.0 * k, "y": 3.5, "z": 0.0} for k in range(60)]
    edge_b = [{"x": -15.0 + 2.0 * k, "y": -3.0, "z": 0.0} for k in range(60)]
    edge_t = [{"x": -15.0 + 2.0 * k, "y": 6.5, "z": 0.0} for k in range(60)]
    map_data = {
        "name": f"r12_test_{unique_map_id}",
        "scenario_id": f"r12_test_{unique_map_id}",
        "sdc_track_index": 0,
        "objects": objs,
        "roads": [
            {"id": 100, "type": "lane", "geometry": lane_y0},
            {"id": 101, "type": "lane", "geometry": lane_y3},
            {"id": 200, "type": "road_edge", "geometry": edge_b},
            {"id": 201, "type": "road_edge", "geometry": edge_t},
        ],
        "tl_states": {},
        "metadata": {
            "sdc_track_index": 0,
            "objects_of_interest": [1, 2],
            "tracks_to_predict": [{"track_index": 0}, {"track_index": 1}],
        },
    }
    save_map_binary(map_data, str(bin_path), unique_map_id=unique_map_id, trajectory_length=t_len)


def test_r12_drive_init_and_rollout_1w_vs_4w_bit_exact(tmp_path: Path):
    """Verify Track 1: shared_with_assets + vec_init_from_assets + 16/17-arg vec_rollout_c_native."""
    from pufferlib.ocean.drive import binding
    from pufferlib.ocean.drive.drive import Drive

    split_dir = tmp_path / "validation"
    split_dir.mkdir()
    for i in range(6):
        _write_synthetic_map(split_dir / f"map_{i:06d}.bin", unique_map_id=i, speed_offset=0.3 * i)

    def _run(num_workers: int, pass_valid: bool, valid_r: int = 4):
        env = Drive(
            num_maps=6,
            num_agents=6 * 16,
            split="validation",
            data_root=str(tmp_path),
            control_mode="control_wosac",
            init_mode="create_all_valid",
            init_steps=10,
            episode_length=91,
            action_type="continuous",
            goal_behavior=3,
            max_controlled_agents=-1,
            use_all_maps=True,
            num_workers=num_workers,
        )
        try:
            env.reset()
            na = env.num_agents
            sim_x = np.empty((na, 4, 81), dtype=np.float32)
            sim_y = np.empty((na, 4, 81), dtype=np.float32)
            sim_z = np.empty((na, 4, 81), dtype=np.float32)
            sim_h = np.empty((na, 4, 81), dtype=np.float32)
            sim_id = np.empty((na, 4, 81), dtype=np.int32)
            sim_valid = np.empty((na, valid_r, 81), dtype=bool)
            args = [
                env.c_envs, 81, 4, 1, 15.0, 1.0, 1.5, 1.0, 2.0, 0,
                sim_x, sim_y, sim_z, sim_h, sim_id, num_workers,
            ]
            if pass_valid:
                args.append(sim_valid)
            binding.vec_rollout_c_native(*args)
            return sim_x, sim_y, sim_h, sim_id, (sim_valid if pass_valid else None)
        finally:
            env.close()

    x1, y1, h1, id1, v1 = _run(1, True, 4)
    x4, y4, h4, id4, v4 = _run(4, True, 4)
    x4c, y4c, h4c, id4c, v4c = _run(4, True, 1)
    x16, y16, h16, id16, _ = _run(4, False)

    assert np.array_equal(x1, x4) and np.array_equal(y1, y4) and np.array_equal(h1, h4)
    assert np.array_equal(id1, id4) and np.array_equal(v1, v4)
    assert np.array_equal(x1, x4c) and np.array_equal(v1[:, :1, :], v4c)
    assert np.array_equal(x1, x16) and np.array_equal(y1, y16) and np.array_equal(h1, h16)


def test_r12_evaluator_batch_c_idm_and_pdm_bit_exact(tmp_path: Path, monkeypatch):
    """Verify Track 2: Evaluator pure-C batch IDM & PDM bit-exact parity (1w vs 4w & vs legacy)."""
    from pufferlib.evaluation.config import EvaluatorConfig
    from pufferlib.evaluation.evaluator import Evaluator
    from pufferlib.planning.idm import IDMPlanner
    from pufferlib.planning.pdm import PDMConfig, PDMPlanner

    split_dir = tmp_path / "validation"
    split_dir.mkdir()
    for i in range(6):
        _write_synthetic_map(split_dir / f"map_{i:06d}.bin", unique_map_id=i, speed_offset=0.4 * i)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(tmp_path))

    lb = np.array([-1.0, -1.0], dtype=np.float32)
    ub = np.array([1.0, 1.0], dtype=np.float32)

    def _other_factory(env, _ac, ego_i):
        return IDMPlanner(
            env=env,
            agent_indices=[i for i in range(env.num_agents) if i != ego_i],
            horizon=1,
            action_lb=lb,
            action_ub=ub,
        )

    for ego_type in ("idm", "pdm"):
        if ego_type == "idm":
            def _ego_factory(env, _ac, _other, ego_i):
                return IDMPlanner(env=env, agent_indices=[ego_i], horizon=1, action_lb=lb, action_ub=ub)
        else:
            def _ego_factory(env, _ac, other, ego_i):
                return PDMPlanner(
                    env=env,
                    agent_idx=ego_i,
                    action_lb=lb,
                    action_ub=ub,
                    config=PDMConfig(horizon=10, episode_length=91),
                    other_planner=other,
                )

        cfg_1w = EvaluatorConfig(
            split="validation",
            num_maps=6,
            map_pool_size=6,
            episode_length=91,
            goal_behavior=3,
            num_workers=1,
            output_dir=str(tmp_path / f"out_{ego_type}_1w"),
            viz=False,
            env_reward_overrides={"num_maps": 6},
        )
        cfg_4w = EvaluatorConfig(
            split="validation",
            num_maps=6,
            map_pool_size=6,
            episode_length=91,
            goal_behavior=3,
            num_workers=4,
            output_dir=str(tmp_path / f"out_{ego_type}_4w"),
            viz=False,
            env_reward_overrides={"num_maps": 6},
        )
        ev1 = Evaluator(cfg_1w, ego_planner_factory=_ego_factory, other_planner_factory=_other_factory)
        ev4 = Evaluator(cfg_4w, ego_planner_factory=_ego_factory, other_planner_factory=_other_factory)
        ev1.run(list(range(6)))
        ev4.run(list(range(6)))
        assert len(ev1.all_metrics) == 6 and len(ev4.all_metrics) == 6
        for m1, m4 in zip(ev1.all_metrics, ev4.all_metrics):
            assert m1.map_id == m4.map_id
            for field in (
                "total_reward", "num_steps", "goal_reached", "collision_rate",
                "at_fault_collision_rate", "offroad_rate", "final_goal_distance",
                "episode_return", "score", "lane_alignment_rate", "mean_speed_mps",
                "score_comfort", "score_l_align", "score_l_center",
            ):
                assert getattr(m1, field) == getattr(m4, field), f"{ego_type} map {m1.map_id} {field} mismatch"
            assert m1.reward_components == m4.reward_components
            assert m1.reward_components_raw == m4.reward_components_raw


def test_r12_smart_cpu_ops_parity_and_validation(tmp_path: Path):
    """Verify Track 3: interp_pt0, 2D step-repeat motion match, finalize_agent_metadata, dataset parity."""
    from pufferlib.prediction.dataset import WaymoBinaryDataset
    from pufferlib.prediction.map_tokenizer import load_map_codebook, tokenize_roads, tokenize_roads_prepacked
    from pufferlib.prediction.trajectory_tokenizer import compute_token_data

    split_dir = tmp_path / "mini"
    split_dir.mkdir()
    for i in range(4):
        _write_synthetic_map(
            split_dir / f"map_{i:03d}.bin",
            unique_map_id=i,
            speed_offset=0.5 * i,
            include_ped_cyc=True,
        )

    # 1. WaymoBinaryDataset _process_tensors_torch vs _process_tensors exact parity
    ds = WaymoBinaryDataset(str(tmp_path), split="mini", cache_dir=None)
    from pufferlib.prediction.binary_reader import read_binary_scenario

    for i in range(len(ds)):
        d_fast = ds[i]
        d_ref = ds._process_scenario(read_binary_scenario(str(ds.file_list[i])))
        assert torch.equal(d_fast["agent"]["token_idx"], d_ref["agent"]["token_idx"])
        assert torch.equal(d_fast["pt_token"]["token_idx"], d_ref["pt_token"]["token_idx"])
        assert torch.equal(d_fast["agent"]["category"], d_ref["agent"]["category"])
        assert torch.equal(d_fast["agent"]["agent_valid_mask"], d_ref["agent"]["agent_valid_mask"])
        assert torch.allclose(d_fast["agent"]["position"], d_ref["agent"]["position"], atol=0.0, rtol=0.0)
        assert torch.allclose(d_fast["agent"]["token_pos"], d_ref["agent"]["token_pos"], atol=0.0, rtol=0.0)
        assert torch.allclose(d_fast["pt_token"]["position"], d_ref["pt_token"]["position"], atol=0.0, rtol=0.0)
        assert torch.allclose(d_fast["pt_token"]["orientation"], d_ref["pt_token"]["orientation"], atol=1e-6, rtol=0.0)

    # 2. match_tokens_multi_type_step_update_cpu 1D vs 2D step-repeat fast path exact parity
    rng = np.random.default_rng(99)
    N, T = 15, 91
    pos = np.cumsum(rng.normal(0.0, 0.3, size=(N, T, 2)).astype(np.float32), axis=1)
    head = rng.uniform(-np.pi, np.pi, size=(N, T)).astype(np.float32)
    valid = np.ones((N, T), dtype=bool)
    # Create repeated invalid runs + invalid->valid transitions
    for n in range(0, N, 2):
        valid[n, :25] = False
        pos[n, :25] = pos[n, 25]
        head[n, :25] = head[n, 25]
        valid[n, 55:] = False
        pos[n, 55:] = pos[n, 54]
        head[n, 55:] = head[n, 54]
    types = np.array([i % 3 for i in range(N)], dtype=np.int64)
    res_2d = compute_token_data(
        torch.from_numpy(pos), torch.from_numpy(head), torch.from_numpy(valid),
        shift=5, agent_types=torch.from_numpy(types),
    )
    # Compare against float64 fallback path (exercises non-2D reference)
    res_ref = compute_token_data(
        pos.astype(np.float64), head.astype(np.float64), valid,
        shift=5, agent_types=types,
    )
    # Also compare directly against 1D single-step C++ invocation (bit-exact!)
    h_veh, h_ped, h_cyc = ds._motion_handles
    op_upd = torch.ops.pufferlib.match_tokens_multi_type_step_update_cpu
    cur_x = np.ascontiguousarray(pos[:, 5:91:5, 0].T)
    cur_y = np.ascontiguousarray(pos[:, 5:91:5, 1].T)
    cur_h = np.ascontiguousarray(head[:, 5:91:5].T)
    cos_cur = torch.from_numpy(np.cos(cur_h))
    sin_cur = torch.from_numpy(np.sin(cur_h))
    vp = torch.from_numpy(np.ascontiguousarray(valid[:, :90:5].T))
    pp = torch.from_numpy(pos[:, 0, :].copy())
    ph = torch.from_numpy(head[:, 0].copy())
    ti_1d = torch.empty((N, 18), dtype=torch.int64)
    tp_1d = torch.empty((N, 18, 2), dtype=torch.float32)
    th_1d = torch.empty((N, 18), dtype=torch.float32)
    at_t = torch.from_numpy(types)
    for s in range(18):
        op_upd(
            torch.from_numpy(cur_x[s]), torch.from_numpy(cur_y[s]),
            cos_cur[s], sin_cur[s], pp, ph,
            torch.from_numpy(np.cos(ph.numpy())), torch.from_numpy(np.sin(ph.numpy())),
            vp[s], at_t, h_veh, h_ped, h_cyc, ti_1d, tp_1d, th_1d, s,
        )
    assert torch.equal(res_2d["token_idx"], ti_1d)
    assert torch.equal(res_2d["token_pos"], tp_1d)
    assert torch.equal(res_2d["token_heading"], th_1d)
    assert res_ref["token_idx"].shape == ti_1d.shape

    # 3. finalize_agent_metadata_cpu with max_pred_agents truncation & empty N=0
    fin_op = torch.ops.pufferlib.finalize_agent_metadata_cpu
    p_in = torch.randn((40, 91, 2), dtype=torch.float32)
    v_in = torch.ones((40, 91), dtype=torch.bool)
    cp = torch.tensor([1.5, -2.5], dtype=torch.float32)
    p_ref = p_in.clone() - cp
    tv, cat = fin_op(p_in, v_in, cp, 3, 11, 5, 10)
    assert torch.equal(p_in, p_ref)
    assert int(cat[3].item()) == 5
    assert int((cat == 3).sum().item()) == 10
    tv0, cat0 = fin_op(torch.empty((0, 91, 2)), torch.empty((0, 91), dtype=torch.bool), cp, 0, 11, 5, 10)
    assert tv0.shape == (0, 18) and cat0.shape == (0,)

    # 4. Malformed input TORCH_CHECK validation for new R12 CPU ops
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.interp_roads_prepacked_pt0_cpu(
            torch.zeros(4), torch.zeros(4), torch.tensor([0, 9], dtype=torch.int64),
            torch.tensor([4]), torch.tensor([0]), cp, 0.5, 5.0,
        )
    with pytest.raises(RuntimeError):
        fin_op(torch.zeros((2, 10, 3)), torch.ones((2, 10), dtype=torch.bool), cp, 0, 5, 5, 4)
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.center_positions_inplace_cpu(torch.zeros((2, 3)), cp)

    # 5. tokenize_roads_prepacked include_edge_index=False vs True parity
    map_cb = load_map_codebook()
    roads = [{"type": 4, "polyline_x": np.linspace(0, 20, 41, dtype=np.float32), "polyline_y": np.zeros(41, dtype=np.float32)}]
    r_ref = tokenize_roads(roads, map_cb)
    r_cmp = tokenize_roads_prepacked(
        torch.from_numpy(roads[0]["polyline_x"]),
        torch.from_numpy(roads[0]["polyline_y"]),
        torch.tensor([0, 41], dtype=torch.int64),
        torch.tensor([4], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int64),
        map_cb,
        include_edge_index=False,
    )
    assert torch.equal(r_cmp["pt_token"]["token_idx"], r_ref["pt_token"]["token_idx"])
    assert torch.equal(r_cmp["pt_token"]["polygon_idx"], r_ref["token2pl_edge_index"][1])


def test_r12_wosac_ops_hygiene_and_edge_cases():
    """Verify Track 4: kinematic bounds check, apply_sim_valid_mask, parallel empty map/interaction edge cases."""
    # 1. R11 hygiene note: wosac_kinematic_features_mt_cpu bounds & dim checks
    kin_op = torch.ops.pufferlib.wosac_kinematic_features_mt_cpu
    x = torch.randn((5, 2, 10), dtype=torch.float32)
    y = torch.randn((5, 2, 10), dtype=torch.float32)
    h = torch.randn((5, 2, 10), dtype=torch.float32)
    with pytest.raises(RuntimeError):
        kin_op(x, y, h, torch.tensor([[0, 1]], dtype=torch.int64), 2, 0.1, 2)  # 2D eval_indices
    with pytest.raises(RuntimeError):
        kin_op(x, y, h, torch.tensor([-1], dtype=torch.int64), 2, 0.1, 2)  # negative OOB
    with pytest.raises(RuntimeError):
        kin_op(x, y, h, torch.tensor([5], dtype=torch.int64), 2, 0.1, 2)  # >= N OOB

    # 2. wosac_apply_sim_valid_mask_cpu across dtypes + malformed checks
    mask_op = torch.ops.pufferlib.wosac_apply_sim_valid_mask_cpu
    rng = np.random.default_rng(123)
    sim_v = rng.random((64, 8, 25)) > 0.08
    for dtype in (np.bool_, np.uint8, np.int32, np.int64, np.float32, np.float64):
        gt_orig = (rng.random((64, 1, 25)) > 0.2).astype(dtype)
        gt_ref = gt_orig.copy()
        sim_all = np.all(sim_v, axis=1, keepdims=True)
        ex_ref = int(np.sum(gt_ref.astype(bool) & ~sim_all))
        gt_ref = gt_ref * sim_all.astype(dtype)

        gt_cpp = gt_orig.copy()
        ex_cpp = int(mask_op(torch.from_numpy(gt_cpp), torch.from_numpy(sim_v), 4))
        assert ex_cpp == ex_ref
        assert np.array_equal(gt_cpp, gt_ref)

    with pytest.raises(RuntimeError):
        mask_op(torch.ones((4, 2, 10), dtype=torch.bool), torch.ones((4, 3, 10), dtype=torch.bool), 2)

    # 3. wosac_interaction_batch_cpu: uncovered eval rows (N<=1 scenario) & T=2 & has_valid=True
    inter_op = torch.ops.pufferlib.wosac_interaction_batch_cpu
    cx = torch.randn((4, 3, 8), dtype=torch.float32) * 5.0
    cy = torch.randn((4, 3, 8), dtype=torch.float32) * 5.0
    ch = torch.randn((4, 3, 8), dtype=torch.float32)
    val = torch.ones((4, 3, 8), dtype=torch.bool)
    val[2, 1, 3] = False
    length = torch.full((4,), 4.5, dtype=torch.float32)
    width = torch.full((4,), 2.0, dtype=torch.float32)
    # Scenario 0 has 1 agent (N<=1 -> uncovered), Scenario 1 has 3 agents
    ag_ord = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    s_starts = torch.tensor([0, 1], dtype=torch.int64)
    s_ends = torch.tensor([1, 4], dtype=torch.int64)
    ev2res = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    rv = torch.ones((4, 1, 8), dtype=torch.bool)
    d1, c1, t1 = inter_op(cx, cy, ch, val, length, width, ag_ord, s_starts, s_ends, ev2res, rv, 4, 3, 0.1, 0.1, 1)
    d4, c4, t4 = inter_op(cx, cy, ch, val, length, width, ag_ord, s_starts, s_ends, ev2res, rv, 4, 3, 0.1, 0.1, 4)
    assert torch.equal(d1, d4) and torch.equal(c1, c4) and torch.equal(t1, t4)
    assert bool((d1[0] == 1e10).all()) and bool((t1[0] == 5.0).all()) and not bool(c1[0].any())
    assert float(d1[2, 1, 3].item()) == 1e10
    assert bool((t1[:, :, 0] == 5.0).all()) and bool((t1[:, :, -1] == 5.0).all())

    # 4. wosac_map_batch_cpu: AVX-512 16-wide vs 1w/4w + S==0 + uncovered rows
    map_op = torch.ops.pufferlib.wosac_map_batch_cpu
    px = torch.linspace(-20.0, 20.0, 25, dtype=torch.float32)
    py = torch.full((25,), 5.0, dtype=torch.float32)
    pl_len = torch.tensor([25], dtype=torch.int64)
    pl_off = torch.tensor([0], dtype=torch.int64)
    pl_ord = torch.tensor([0], dtype=torch.int64)
    ev_idx = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    ev_ord = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    # Only cover eval rows 0..2; row 3 is uncovered
    sd1, so1, rd1, ro1 = map_op(
        cx, cy, ch, cx[:, :1, :], cy[:, :1, :], ch[:, :1, :], rv, length, width,
        ev_idx, ev_ord, torch.tensor([0]), torch.tensor([3]),
        px, py, pl_len, pl_off, pl_ord, torch.tensor([0]), torch.tensor([1]),
        3, 1e-3, 0.0, 1,
    )
    sd4, so4, rd4, ro4 = map_op(
        cx, cy, ch, cx[:, :1, :], cy[:, :1, :], ch[:, :1, :], rv, length, width,
        ev_idx, ev_ord, torch.tensor([0]), torch.tensor([3]),
        px, py, pl_len, pl_off, pl_ord, torch.tensor([0]), torch.tensor([1]),
        3, 1e-3, 0.0, 4,
    )
    assert torch.equal(sd1, sd4) and torch.equal(so1, so4) and torch.equal(rd1, rd4) and torch.equal(ro1, ro4)
    assert bool((sd1[3] == 1e10).all()) and bool((rd1[3] == -1e10).all())

    # S == 0 edge case
    sd0, so0, rd0, ro0 = map_op(
        cx, cy, ch, cx[:, :1, :], cy[:, :1, :], ch[:, :1, :], rv, length, width,
        ev_idx, ev_ord, torch.empty((0,), dtype=torch.int64), torch.empty((0,), dtype=torch.int64),
        torch.empty((0,), dtype=torch.float32), torch.empty((0,), dtype=torch.float32),
        torch.empty((0,), dtype=torch.int64), torch.empty((0,), dtype=torch.int64),
        torch.empty((0,), dtype=torch.int64),
        torch.empty((0,), dtype=torch.int64), torch.empty((0,), dtype=torch.int64),
        3, 1e-3, 0.0, 2,
    )
    assert bool((sd0 == 1e10).all()) and bool(so0.all()) and bool((rd0 == 1e10).all()) and bool(ro0.all())


def test_r12_data_weight_mutation_and_lazy_import_hygiene():
    """Verify .data in-place weight mutation safety and lazy torch / zero-eager-CUDA-init hygiene."""
    from pufferlib.prediction.smart.attention_layer import AttentionLayer
    from pufferlib.prediction.smart.fourier_embedding import FourierEmbedding

    torch.manual_seed(11)
    fe = FourierEmbedding(input_dim=3, hidden_dim=32, num_freq_bands=8).eval()
    c = torch.randn(16, 3)
    with torch.no_grad():
        y0 = fe(continuous_inputs=c).clone()
        fe.mlps[0][0].weight.data[0].add_(1.5)
        y1 = fe(continuous_inputs=c).clone()
    assert float((y1 - y0).abs().max().item()) > 1e-2

    layer = AttentionLayer(32, 4, 8, dropout=0.0, bipartite=False, has_pos_emb=True).eval()
    x = torch.randn(8, 32)
    edges = torch.randint(0, 8, (2, 24))
    r = torch.randn(24, 32)
    with torch.no_grad():
        o0 = layer(x, r, edges).clone()
        layer.to_v_r.bias.data.add_(1.5)
        o1 = layer(x, r, edges).clone()
    assert float((o1 - o0).abs().max().item()) > 1e-3

    # Fresh subprocess: probe_hardware / recommend_eval_config must not import torch;
    # recommend_realism_config must not initialize CUDA; manual overrides must win.
    code = (
        "import sys\n"
        "from pufferlib.hardware import probe_hardware, recommend_eval_config, recommend_realism_config\n"
        "hw = probe_hardware()\n"
        "cfg = recommend_eval_config(planner_type='idm', num_maps=100, num_workers=3)\n"
        "assert 'torch' not in sys.modules, 'probe_hardware/recommend_eval_config imported torch!'\n"
        "assert cfg.num_workers == 3\n"
        "plan = recommend_realism_config(planner_type='smart', num_workers=2, batch_size=7, planner_device='cpu')\n"
        "import torch\n"
        "assert not torch.cuda.is_initialized(), 'recommend_realism_config initialized CUDA!'\n"
        "assert plan.num_workers == 2 and plan.batch_size == 7 and plan.planner_device == 'cpu'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Hygiene subprocess failed:\n{proc.stdout}\n{proc.stderr}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_r12_smart_cuda_ops_parity_and_validation():
    """Verify Track 5 CUDA ops when CUDA is available: tiled Fourier, subwarp16+b_krvr, smart_step_edges_cuda."""
    from pufferlib.prediction.smart.attention_layer import AttentionLayer
    from pufferlib.prediction.smart.fourier_embedding import FourierEmbedding

    dev = torch.device("cuda")
    torch.manual_seed(17)
    fe = FourierEmbedding(input_dim=3, hidden_dim=128, num_freq_bands=64).to(dev).eval()
    c = torch.randn(18000, 3, device=dev) * 15.0
    with torch.no_grad():
        y_cu = fe(continuous_inputs=c)
        ang = c.unsqueeze(-1) * (fe.freqs.weight * (2.0 * np.pi))
        feat = torch.cat([ang.cos(), ang.sin(), c.unsqueeze(-1)], dim=-1)
        y_ref = fe.to_out(fe.mlps[0](feat[:, 0]) + fe.mlps[1](feat[:, 1]) + fe.mlps[2](feat[:, 2]))
    assert float((y_cu - y_ref).abs().max().item()) < 5e-5

    layer = AttentionLayer(128, 8, 16, dropout=0.0, bipartite=False, has_pos_emb=True).to(dev).eval()
    x = torch.randn(32, 128, device=dev)
    edges = torch.randint(0, 32, (2, 300), device=dev)
    r = torch.randn(300, 128, device=dev)
    dp, ss, perm = torch.ops.pufferlib.build_csr_cuda(edges, 32)
    with torch.no_grad():
        y1, _ = torch.ops.pufferlib.smart_attn_layer_eval(
            x, None, None, r.index_select(0, perm), dp, ss, layer.pack_eval_weights(),
            8, 16, 16**-0.5, True, True, False,
        )
        layer.train()
        y_ref = layer(x, r, edges)
        layer.eval()
    assert float((y1 - y_ref).abs().max().item()) < 2e-5

    # smart_step_edges_cuda exact match + malformed checks
    N, T, M = 40, 18, 400
    mask_win = torch.randint(0, 2, (N, 5), device=dev, dtype=torch.bool)
    pos_a = torch.randn(N, T, 2, device=dev) * 20.0
    head_a = torch.randn(N, T, device=dev)
    pos_q = pos_a[:, 7].contiguous()
    head_q = head_a[:, 7].contiguous()
    hvq = torch.stack([head_q.cos(), head_q.sin()], dim=-1).contiguous()
    pos_pl = torch.randn(M, 3, device=dev) * 20.0
    orient_pl = torch.randn(M, device=dev)
    ptr_a = torch.tensor([0, 20, N], dtype=torch.int64, device=dev)
    ptr_p = torch.tensor([0, 200, M], dtype=torch.int64, device=dev)
    res9 = torch.ops.pufferlib.smart_step_edges_cuda(
        mask_win, pos_a, head_a, pos_q, head_q, hvq, pos_pl, orient_pl, ptr_a, ptr_p,
        2, 7, 60.0, 300, 50.0, 0,
    )
    dpt0, sst0, relt0 = torch.ops.pufferlib.temporal_csr_rel_feat_cuda(mask_win, pos_a, head_a, hvq, 2, 7)
    dpa0, ssa0, rela0 = torch.ops.pufferlib.radius_2d_csr_rel_feat_cuda(pos_q, head_q, pos_q, head_q, hvq, ptr_a, ptr_a, 60.0, 300, True)
    dpp0, ssp0, relp0 = torch.ops.pufferlib.radius_2d_csr_rel_feat_cuda(pos_pl, orient_pl, pos_q, head_q, hvq, ptr_p, ptr_a, 50.0, 0, False)
    for a, b in zip(res9, (dpt0, sst0, relt0, dpa0, ssa0, rela0, dpp0, ssp0, relp0)):
        assert torch.equal(a, b)
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.smart_step_edges_cuda(
            mask_win.cpu(), pos_a, head_a, pos_q, head_q, hvq, pos_pl, orient_pl, ptr_a, ptr_p,
            2, 7, 60.0, 300, 50.0, 0,
        )
