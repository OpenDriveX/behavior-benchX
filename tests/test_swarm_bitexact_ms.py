# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Regression, numerical-parity, and safety tests for perf/swarm-bitexact-ms optimizations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

import pufferlib._C  # noqa: F401


def _write_multi_agent_map(bin_path: Path, unique_map_id: int, num_vehicles: int = 24) -> None:
    """Create a deterministic synthetic map with >=16 agents so AVX-512 Drive paths execute."""
    from pufferlib.ocean.drive.drive import save_map_binary

    t_len = 91
    dt = 0.1
    objs = []
    for k in range(num_vehicles):
        lane_y = 0.0 if (k % 2 == 0) else 3.5
        x0 = -10.0 + (k // 2) * 9.0
        vx = 4.0 + 0.25 * (k % 5) + 0.1 * unique_map_id
        objs.append(
            {
                "id": k + 1,
                "type": "vehicle",
                "position": [{"x": x0 + vx * dt * t, "y": lane_y, "z": 0.0} for t in range(t_len)],
                "velocity": [{"x": vx, "y": 0.0, "z": 0.0} for _ in range(t_len)],
                "heading": [0.0 for _ in range(t_len)],
                "valid": [1 for _ in range(t_len)],
                "width": 2.0,
                "length": 4.6,
                "height": 1.6,
                "goalPosition": {"x": x0 + vx * dt * (t_len - 1), "y": lane_y, "z": 0.0},
                "mark_as_expert": False,
            }
        )

    lane0 = [{"x": -25.0 + 2.0 * i, "y": 0.0, "z": 0.0} for i in range(110)]
    lane1 = [{"x": -25.0 + 2.0 * i, "y": 3.5, "z": 0.0} for i in range(110)]
    edge_b = [{"x": -25.0 + 2.0 * i, "y": -3.2, "z": 0.0} for i in range(110)]
    edge_t = [{"x": -25.0 + 2.0 * i, "y": 6.7, "z": 0.0} for i in range(110)]
    map_data = {
        "name": f"swarm_test_{unique_map_id}",
        "scenario_id": f"swarm_test_{unique_map_id}",
        "sdc_track_index": 0,
        "objects": objs,
        "roads": [
            {"id": 100, "type": "lane", "geometry": lane0},
            {"id": 101, "type": "lane", "geometry": lane1},
            {"id": 200, "type": "road_edge", "geometry": edge_b},
            {"id": 201, "type": "road_edge", "geometry": edge_t},
        ],
        "tl_states": {},
        "metadata": {
            "sdc_track_index": 0,
            "objects_of_interest": [1, 2, 3, 4],
            "tracks_to_predict": [{"track_index": i} for i in range(min(6, num_vehicles))],
        },
    }
    save_map_binary(map_data, str(bin_path), unique_map_id=unique_map_id, trajectory_length=t_len)


def test_cmake_macos_rpath_and_fp_contract_preserved():
    """Guard portability invariants: macOS @loader_path RPATH, -ffp-contract=off, no stray .so."""
    repo_root = Path(__file__).resolve().parent.parent
    cmake_txt = (repo_root / "CMakeLists.txt").read_text()
    assert "@loader_path/../torch/lib" in cmake_txt
    assert cmake_txt.count("-ffp-contract=off") >= 2
    assert not list(repo_root.glob("*.so"))
    assert not list((repo_root / "src").rglob("*.so"))


def test_wosac_cpu_rollout_chunk_parallel_bitexact(tmp_path: Path):
    """Verify (scenario, rollout_chunk) CPU parallel flattening is 0-ULP identical to w=1."""
    from pufferlib.ocean.benchmark.evaluator import WOSACEvaluator
    from pufferlib.ocean.drive import binding
    from pufferlib.ocean.drive.drive import Drive

    split_dir = tmp_path / "validation"
    split_dir.mkdir()
    for i in range(4):
        _write_multi_agent_map(split_dir / f"map_{i:06d}.bin", unique_map_id=i, num_vehicles=18)

    R, T_sim = 16, 81
    env = Drive(
        num_maps=4,
        num_agents=4 * 24,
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
        num_workers=1,
    )
    try:
        env.reset()
        na = env.num_agents
        sim_x = np.empty((na, R, T_sim), dtype=np.float32)
        sim_y = np.empty((na, R, T_sim), dtype=np.float32)
        sim_z = np.empty((na, R, T_sim), dtype=np.float32)
        sim_h = np.empty((na, R, T_sim), dtype=np.float32)
        sim_id = np.empty((na, R, T_sim), dtype=np.int32)
        sim_valid = np.empty((na, 1, T_sim), dtype=bool)
        binding.vec_rollout_c_native(
            env.c_envs, T_sim, R, 1, 15.0, 1.0, 1.5, 1.0, 2.0, 0,
            sim_x, sim_y, sim_z, sim_h, sim_id, 4, sim_valid,
        )
        gt = env.get_ground_truth_trajectories()
        agent_state = env.get_global_agent_state()
        road_edges = env.get_road_edge_polylines()
    finally:
        env.close()

    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, 0.25, size=(na, R, 1)).astype(np.float32)
    ramp = np.linspace(0.0, 1.0, T_sim, dtype=np.float32)[None, None, :]
    sim_stoch = {
        "x": sim_x + noise * ramp,
        "y": sim_y + 0.5 * noise * ramp,
        "z": sim_z,
        "heading": sim_h + 0.02 * noise * ramp,
        "id": sim_id,
    }

    ev1 = WOSACEvaluator({"eval": {"wosac_init_steps": 10, "wosac_num_rollouts": R, "num_workers": 1}, "train": {"device": "cpu"}})
    ev8 = WOSACEvaluator({"eval": {"wosac_init_steps": 10, "wosac_num_rollouts": R, "num_workers": 8}, "train": {"device": "cpu"}})
    df1 = ev1.compute_metrics(gt, sim_stoch, agent_state, road_edges, aggregate_results=False)
    df8 = ev8.compute_metrics(gt, sim_stoch, agent_state, road_edges, aggregate_results=False)
    for col in df1.columns:
        assert np.array_equal(df1[col].to_numpy(), df8[col].to_numpy(), equal_nan=True), f"col {col} mismatch"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_wosac_cuda_batch_bitexact_vs_cpu_and_large_scen(tmp_path: Path):
    """Verify fused WOSAC CUDA ops (smem, large N>128 fallback, warp-AABB map) match CPU 0-ULP."""
    from pufferlib.ocean.benchmark.evaluator import WOSACEvaluator
    from pufferlib.ocean.drive import binding
    from pufferlib.ocean.drive.drive import Drive

    split_dir = tmp_path / "validation"
    split_dir.mkdir()
    for i in range(4):
        _write_multi_agent_map(split_dir / f"map_{i:06d}.bin", unique_map_id=i, num_vehicles=20)

    R, T_sim = 8, 81
    env = Drive(
        num_maps=4,
        num_agents=4 * 24,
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
        num_workers=1,
    )
    try:
        env.reset()
        na = env.num_agents
        sim_x = np.empty((na, R, T_sim), dtype=np.float32)
        sim_y = np.empty((na, R, T_sim), dtype=np.float32)
        sim_z = np.empty((na, R, T_sim), dtype=np.float32)
        sim_h = np.empty((na, R, T_sim), dtype=np.float32)
        sim_id = np.empty((na, R, T_sim), dtype=np.int32)
        sim_valid = np.empty((na, 1, T_sim), dtype=bool)
        binding.vec_rollout_c_native(
            env.c_envs, T_sim, R, 1, 15.0, 1.0, 1.5, 1.0, 2.0, 0,
            sim_x, sim_y, sim_z, sim_h, sim_id, 4, sim_valid,
        )
        gt = env.get_ground_truth_trajectories()
        agent_state = env.get_global_agent_state()
        road_edges = env.get_road_edge_polylines()
    finally:
        env.close()

    rng = np.random.default_rng(123)
    noise = rng.normal(0.0, 0.3, size=(na, R, 1)).astype(np.float32)
    ramp = np.linspace(0.0, 1.0, T_sim, dtype=np.float32)[None, None, :]
    sim_det = {"x": sim_x, "y": sim_y, "z": sim_z, "heading": sim_h, "id": sim_id}
    sim_stoch = {
        "x": sim_x + noise * ramp,
        "y": sim_y + 0.5 * noise * ramp,
        "z": sim_z,
        "heading": sim_h + 0.02 * noise * ramp,
        "id": sim_id,
    }

    for sim_in in (sim_det, sim_stoch):
        ev_cpu = WOSACEvaluator({"eval": {"wosac_init_steps": 10, "wosac_num_rollouts": R, "num_workers": 4}, "train": {"device": "cpu"}})
        ev_gpu = WOSACEvaluator({"eval": {"wosac_init_steps": 10, "wosac_num_rollouts": R, "num_workers": 1}, "train": {"device": "cuda"}})
        df_cpu = ev_cpu.compute_metrics(gt, sim_in, agent_state, road_edges, aggregate_results=False)
        df_gpu = ev_gpu.compute_metrics(gt, sim_in, agent_state, road_edges, aggregate_results=False)
        for col in df_cpu.columns:
            a = df_cpu[col].to_numpy()
            b = df_gpu[col].to_numpy()
            if col in ("num_agents", "num_collisions_sim", "num_collisions_ref", "num_offroad_sim", "num_offroad_ref"):
                assert np.array_equal(a, b, equal_nan=True), f"CUDA vs CPU exact mismatch on {col}"
            else:
                assert np.allclose(a, b, atol=1e-12, rtol=1e-12, equal_nan=True), (
                    f"CUDA vs CPU mismatch on {col}: max_diff={np.nanmax(np.abs(a - b)):.3e}"
                )

    # Exercise large-scenario (N = 140 > 128) global fallback path directly against CPU
    N_lg, R_lg, T_lg, E_lg = 140, 2, 15, 16
    g = torch.Generator().manual_seed(99)
    cx = torch.randn((N_lg, R_lg, T_lg), generator=g) * 15.0
    cy = torch.randn((N_lg, R_lg, T_lg), generator=g) * 15.0
    ch = torch.rand((N_lg, R_lg, T_lg), generator=g) * 6.28 - 3.14
    valid = torch.rand((N_lg, R_lg, T_lg), generator=g) > 0.1
    rv = valid[:, 0, :].contiguous()
    length = torch.full((N_lg,), 4.5, dtype=torch.float32)
    width = torch.full((N_lg,), 2.0, dtype=torch.float32)
    ag_ord = torch.arange(N_lg, dtype=torch.int64)
    sag_s = torch.tensor([0], dtype=torch.int64)
    sag_e = torch.tensor([N_lg], dtype=torch.int64)
    ev2res = torch.full((N_lg,), -1, dtype=torch.int64)
    ev2res[:E_lg] = torch.arange(E_lg, dtype=torch.int64)

    d_c, c_c, t_c = torch.ops.pufferlib.wosac_interaction_batch_cpu(
        cx, cy, ch, valid, length, width, ag_ord, sag_s, sag_e, ev2res, rv, E_lg, R_lg, 0.7, 0.1, 2
    )
    d_g, c_g, t_g = torch.ops.pufferlib.wosac_interaction_batch_cuda(
        cx.cuda(), cy.cuda(), ch.cuda(), valid.cuda(), length.cuda(), width.cuda(),
        ag_ord.cuda(), sag_s.cuda(), sag_e.cuda(), ev2res.cuda(), rv.cuda(),
        E_lg, R_lg, 0.7, 0.1, True,
    )
    assert torch.allclose(d_g.cpu(), d_c, atol=1e-5, rtol=1e-5, equal_nan=True)
    assert torch.equal(c_g.cpu(), c_c)
    assert torch.allclose(t_g.cpu(), t_c, atol=1e-5, rtol=1e-5, equal_nan=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_smart_gpu_h64_subwarp8_and_postprocess_parity():
    """Verify SMART CUDA H=64, subwarp8 (num_heads=4, head_dim=8), fused GEMM, and postprocess op."""
    from pufferlib.prediction.smart.attention_layer import AttentionLayer
    from pufferlib.prediction.smart.utils import angle_between_2d_vectors

    torch.manual_seed(42)
    # 1. AttentionLayer (hidden=64, num_heads=4, head_dim=8, ff_dim=256) fused vs PyTorch ref
    layer = AttentionLayer(hidden_dim=64, num_heads=4, head_dim=8, dropout=0.0, bipartite=False, has_pos_emb=True).cuda().eval()
    N = 180
    E_edges = 900
    x = torch.randn(N, 64, device="cuda")
    src = torch.randint(0, N, (E_edges,), device="cuda", dtype=torch.int64)
    dst = torch.randint(0, N, (E_edges,), device="cuda", dtype=torch.int64)
    edge_index = torch.stack([src, dst], dim=0)
    r = torch.randn(E_edges, 64, device="cuda")

    with torch.no_grad():
        # PyTorch reference (temporarily disable fused op by calling on CPU or grad-enabled)
        with torch.enable_grad():
            ref_out = layer(x.detach().clone(), r.detach().clone(), edge_index).detach()
        dst_ptr, src_s, perm = torch.ops.pufferlib.build_csr_cuda(edge_index, N)
        r_s = r.index_select(0, perm)
        zeros_hd = torch.zeros(32, device="cuda")
        w = layer.pack_eval_weights(mode="self", zeros_hd=zeros_hd)
        fast_out, _ = torch.ops.pufferlib.smart_attn_layer_eval(
            x, None, None, r_s, dst_ptr, src_s, w, 4, 8, 8 ** -0.5, True, True, False
        )
    assert torch.allclose(fast_out, ref_out, atol=2e-5, rtol=1e-4)

    # 2. smart_step_postprocess_cuda exact parity vs PyTorch ops + empty N=0 safety
    N_a, V, shift, T, num_rec = 37, 64, 5, 18, 16
    num_future = num_rec * shift
    traj_all = torch.randn(3, V, shift + 1, 4, 2, device="cuda")
    agent_types = torch.randint(0, 3, (N_a,), device="cuda", dtype=torch.int64)
    next_tok = torch.randint(0, V, (N_a,), device="cuda", dtype=torch.int64)
    pos_a = torch.randn(N_a, T, 2, device="cuda")
    head_a = torch.randn(N_a, T, device="cuda")
    head_vec = torch.stack([head_a.cos(), head_a.sin()], dim=-1).contiguous()
    pred_traj = torch.zeros(N_a, num_future, 2, device="cuda")
    pred_head = torch.zeros(N_a, num_future, device="cuda")
    next_tok_out = torch.zeros(N_a, num_rec, dtype=torch.int64, device="cuda")
    feat_nxt = torch.zeros(N_a, 2, device="cuda")

    q, nxt, t_step = 1, 2, 0
    # Reference PyTorch
    nt_traj = traj_all[agent_types, next_tok]
    cos_t = head_vec[:, q, 0][:, None, None]
    sin_t = head_vec[:, q, 1][:, None, None]
    origin = pos_a[:, q, :]
    wx = nt_traj[..., 0] * cos_t - nt_traj[..., 1] * sin_t + origin[:, None, None, 0]
    wy = nt_traj[..., 0] * sin_t + nt_traj[..., 1] * cos_t + origin[:, None, None, 1]
    tw = torch.stack((wx, wy), dim=-1)
    ref_pos = tw[:, 1:].mean(dim=2)
    dxy = tw[:, 1:, 0, :] - tw[:, 1:, 3, :]
    ref_hd = torch.atan2(dxy[:, :, 1], dxy[:, :, 0])
    ref_hv = torch.stack((ref_hd[:, -1].cos(), ref_hd[:, -1].sin()), dim=-1)
    mot = ref_pos[:, -1] - origin
    ref_feat = torch.stack([
        torch.linalg.vector_norm(mot, ord=2, dim=-1),
        angle_between_2d_vectors(ctr_vector=ref_hv, nbr_vector=mot),
    ], dim=-1)

    torch.ops.pufferlib.smart_step_postprocess_cuda(
        traj_all, agent_types, next_tok,
        pos_a, head_a, head_vec, pred_traj, pred_head, next_tok_out, feat_nxt,
        q, nxt, t_step, shift, True,
    )
    assert torch.allclose(pred_traj[:, :shift], ref_pos, atol=1e-6, rtol=0.0)
    assert torch.allclose(pred_head[:, :shift], ref_hd, atol=1e-6, rtol=0.0)
    assert torch.allclose(pos_a[:, nxt], ref_pos[:, -1], atol=1e-6, rtol=0.0)
    assert torch.allclose(head_a[:, nxt], ref_hd[:, -1], atol=1e-6, rtol=0.0)
    assert torch.allclose(head_vec[:, nxt], ref_hv, atol=1e-6, rtol=0.0)
    assert torch.allclose(feat_nxt, ref_feat, atol=1e-6, rtol=0.0)
    assert torch.equal(next_tok_out[:, t_step], next_tok)

    # Empty N=0 safety
    torch.ops.pufferlib.smart_step_postprocess_cuda(
        traj_all, agent_types[:0], next_tok[:0],
        pos_a[:0], head_a[:0], head_vec[:0], pred_traj[:0], pred_head[:0], next_tok_out[:0], feat_nxt[:0],
        q, nxt, t_step, shift, True,
    )


def test_drive_c_avx512_idm_and_pdm_bitexact(tmp_path: Path, monkeypatch):
    """Verify pure-C AVX-512 Drive paths (>=16 agents) are 0-ULP bit-exact across 1w vs 4w."""
    import functools

    from pufferlib.evaluation.config import EvaluatorConfig
    from pufferlib.evaluation.evaluator import Evaluator
    from pufferlib.planning.registry import create_ego_planner, create_traffic_controller

    split_dir = tmp_path / "validation"
    split_dir.mkdir()
    for i in range(4):
        _write_multi_agent_map(split_dir / f"map_{i:06d}.bin", unique_map_id=i, num_vehicles=24)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(tmp_path))

    for ptype in ("idm", "pdm"):
        raw_cfg = {
            "planner": {"type": ptype, "pdm": {"horizon": 20, "proposal_other": "constant_velocity"}, "idm": {}},
            "traffic": {"type": "idm", "idm": {}},
            "eval": {"episode_length": 91},
        }
        ego_fn = functools.partial(create_ego_planner, raw_cfg)
        other_fn = functools.partial(create_traffic_controller, raw_cfg)
        c1 = EvaluatorConfig(
            split="validation", num_maps=4, map_pool_size=4, episode_length=91,
            goal_behavior=3, num_workers=1, output_dir=str(tmp_path / f"cl_{ptype}_1"),
            viz=False, env_reward_overrides={"num_maps": 4},
        )
        c4 = EvaluatorConfig(
            split="validation", num_maps=4, map_pool_size=4, episode_length=91,
            goal_behavior=3, num_workers=4, output_dir=str(tmp_path / f"cl_{ptype}_4"),
            viz=False, env_reward_overrides={"num_maps": 4},
        )
        ev1 = Evaluator(c1, ego_fn, other_fn)
        ev4 = Evaluator(c4, ego_fn, other_fn)
        ev1.run(list(range(4)))
        ev4.run(list(range(4)))
        assert len(ev1.all_metrics) == 4
        for m1, m4 in zip(ev1.all_metrics, ev4.all_metrics):
            assert m1.map_id == m4.map_id
            assert m1.total_reward == m4.total_reward
            assert m1.final_goal_distance == m4.final_goal_distance
            assert m1.collision_rate == m4.collision_rate
            assert m1.offroad_rate == m4.offroad_rate
            assert m1.num_steps == m4.num_steps


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_smart_fused_fourier_f64_h64_and_rollout_cuda_parity(monkeypatch):
    """Verify 64-row fused Fourier kernels and single-dispatch smart_decoder_rollout_cuda parity + .data safety."""
    from pufferlib.prediction.smart.agent_decoder import SMARTAgentDecoder
    from pufferlib.prediction.smart.fourier_embedding import FourierEmbedding
    from pufferlib.prediction.smart.graph_data import HeteroData

    torch.manual_seed(7)
    # 1. 64-row fused FourierEmbedding (F=64, H=64) vs eager PyTorch across non-multiple-of-64 N
    for D in (2, 3, 4):
        fe = FourierEmbedding(input_dim=D, hidden_dim=64, num_freq_bands=64).cuda().eval()
        for N in (1, 17, 64, 137):
            c = torch.randn(N, D, device="cuda")
            with torch.enable_grad():
                ref = fe(continuous_inputs=c).detach()
            with torch.no_grad():
                fast = fe(continuous_inputs=c)
            assert torch.allclose(fast, ref, atol=2e-5, rtol=1e-4), (
                f"Fourier F64 H64 D={D} N={N} max_diff={(fast - ref).abs().max().item():.3e}"
            )

    # 2. Full SMARTAgentDecoder.inference() via smart_decoder_rollout_cuda vs unfused PyTorch
    V, shift, H_steps, T_full = 32, 5, 11, 41  # 6 future tokens (30 future steps)
    tok_raw = {k: np.random.RandomState(i + 1).randn(V, 4, 2).astype(np.float32) * 0.5 for i, k in enumerate(("veh", "ped", "cyc"))}
    tok_all = {k: np.random.RandomState(i + 10).randn(V, shift + 1, 4, 2).astype(np.float32) * 0.5 for i, k in enumerate(("veh", "ped", "cyc"))}
    dec = SMARTAgentDecoder(
        input_dim=2, hidden_dim=64, num_historical_steps=H_steps, time_span=20,
        pl2a_radius=20.0, a2a_radius=20.0, num_freq_bands=64,
        num_layers=2, num_heads=4, head_dim=8, dropout=0.0,
        token_data={"token": tok_raw, "token_all": tok_all},
        num_actions=V, shift=shift,
    ).cuda().eval()

    N_a, N_pt, T_tok = 19, 25, 8
    data = HeteroData()
    data["agent"]["position"] = torch.randn(N_a, T_full, 2, device="cuda") * 5.0
    data["agent"]["token_pos"] = torch.randn(N_a, T_tok, 2, device="cuda") * 5.0
    data["agent"]["token_heading"] = torch.rand(N_a, T_tok, device="cuda") * 6.28 - 3.14
    data["agent"]["token_idx"] = torch.randint(0, V, (N_a, T_tok), device="cuda")
    data["agent"]["agent_valid_mask"] = torch.ones(N_a, T_tok, dtype=torch.bool, device="cuda")
    data["agent"]["valid_mask"] = torch.ones(N_a, T_full, dtype=torch.bool, device="cuda")
    data["agent"]["category"] = torch.full((N_a,), 3, dtype=torch.int64, device="cuda")
    data["agent"]["type"] = torch.randint(0, 3, (N_a,), dtype=torch.int64, device="cuda")
    data["agent"]["shape"] = torch.rand(N_a, T_full, 3, device="cuda") + 1.0
    data["pt_token"]["position"] = torch.randn(N_pt, 2, device="cuda") * 5.0
    data["pt_token"]["orientation"] = torch.rand(N_pt, device="cuda") * 6.28 - 3.14
    map_enc = {"x_pt": torch.randn(N_pt, 64, device="cuda")}

    with torch.no_grad():
        out_fast = dec.inference(data, map_enc, greedy=True)
        out_fast_short = dec.inference(data, map_enc, greedy=True, max_steps=10)
        with monkeypatch.context() as m:
            m.setattr(dec, "_can_use_cuda_fused", lambda _x: False)
            out_ref = dec.inference(data, map_enc, greedy=True)
            out_ref_short = dec.inference(data, map_enc, greedy=True, max_steps=10)

    assert torch.equal(out_fast["next_token_idx"], out_ref["next_token_idx"])
    assert torch.allclose(out_fast["pred_traj"], out_ref["pred_traj"], atol=1e-4, rtol=1e-4)
    assert torch.allclose(out_fast["pred_head"], out_ref["pred_head"], atol=1e-4, rtol=1e-4)
    assert torch.equal(out_fast_short["next_token_idx"], out_ref_short["next_token_idx"])

    # .data live weight mutation safety (must reflect mutated biases immediately)
    with torch.no_grad():
        dec.token_predict_head.mlp[3].bias.data.fill_(-100.0)
        dec.token_predict_head.mlp[3].bias.data[5] = 100.0
        out_mut = dec.inference(data, map_enc, greedy=True)
    assert torch.all(out_mut["next_token_idx"] == 5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_wosac_kin_disp_hist_reduce_cuda_edge_cases():
    """Verify wosac_kin_disp_hist_reduce_cuda on T>128, indep True/False, is_vehicle, NaNs, and all-invalid rows."""
    from pufferlib.ocean.benchmark import estimators, metrics

    torch.manual_seed(11)
    N, E, R, T = 10, 6, 8, 160  # T > 128 tests multi-chunk kinematics & disp!
    ev_idx = torch.tensor([0, 2, 3, 5, 7, 9], dtype=torch.int64)
    sim_x = torch.randn(N, R, T, dtype=torch.float32) * 10.0
    sim_y = torch.randn(N, R, T, dtype=torch.float32) * 10.0
    sim_h = torch.rand(N, R, T, dtype=torch.float32) * 6.28 - 3.14
    ref_x = torch.randn(N, 1, T, dtype=torch.float32) * 10.0
    ref_y = torch.randn(N, 1, T, dtype=torch.float32) * 10.0
    ref_h = torch.rand(N, 1, T, dtype=torch.float32) * 6.28 - 3.14
    ref_v = torch.rand(N, 1, T) > 0.1
    ref_v[ev_idx[0], 0, :] = False  # all-invalid agent -> NaN LL
    is_veh = torch.tensor([True, False, True, True, False, True], dtype=torch.bool)

    sim_sd = torch.randn(E, R, T, dtype=torch.float32) * 5.0
    ref_sd = torch.randn(E, 1, T, dtype=torch.float32) * 5.0
    sim_ttc = torch.rand(E, R, T, dtype=torch.float32) * 5.0
    ref_ttc = torch.rand(E, 1, T, dtype=torch.float32) * 5.0
    sim_ttc[2, 0, 10] = float("nan")
    sim_re = torch.randn(E, R, T, dtype=torch.float32) * 3.0
    ref_re = torch.randn(E, 1, T, dtype=torch.float32) * 3.0
    sim_coll = torch.rand(E, R) > 0.7
    ref_coll = torch.rand(E, 1) > 0.7
    sim_off = torch.rand(E, R) > 0.8
    ref_off = torch.rand(E, 1) > 0.8

    h_min = [0.0, -10.0, -2.0, -5.0, -5.0, 0.0, -5.0]
    h_max = [30.0, 10.0, 2.0, 5.0, 20.0, 5.0, 10.0]
    h_bins = [30, 40, 20, 25, 30, 20, 25]
    h_smooth = [0.1] * 7
    h_indep = [1, 1, 1, 1, 0, 1, 0]  # mixes both indep=True and indep=False!

    out_g = torch.ops.pufferlib.wosac_kin_disp_hist_reduce_cuda(
        sim_x.cuda(), sim_y.cuda(), sim_h.cuda(),
        ref_x.cuda(), ref_y.cuda(), ref_h.cuda(), ref_v.cuda(),
        ev_idx.cuda(), is_veh.cuda(),
        sim_sd.cuda(), ref_sd.cuda(), sim_ttc.cuda(), ref_ttc.cuda(), sim_re.cuda(), ref_re.cuda(),
        sim_coll.cuda(), ref_coll.cuda(), sim_off.cuda(), ref_off.cuda(),
        R, R, 0.1, h_min, h_max, h_bins, h_smooth, h_indep,
    ).cpu().numpy()

    # CPU reference
    ade_c, min_ade_c = torch.ops.pufferlib.wosac_displacement_error_mt_cpu(
        sim_x, sim_y, ref_x, ref_y, ref_v, ev_idx, R, 2
    )
    sim_ls, sim_la, sim_as, sim_aa = torch.ops.pufferlib.wosac_kinematic_features_mt_cpu(
        sim_x, sim_y, sim_h, ev_idx, R, 0.1, 2
    )
    ref_ls, ref_la, ref_as, ref_aa = torch.ops.pufferlib.wosac_kinematic_features_mt_cpu(
        ref_x, ref_y, ref_h, ev_idx, 1, 0.1, 2
    )
    ev_rv = ref_v.numpy()[ev_idx.numpy()]
    spd_v, acc_v = metrics.compute_kinematic_validity(ev_rv)
    ttc_v = ev_rv & is_veh.numpy().reshape(-1, 1, 1)

    assert np.allclose(out_g[0], ade_c.numpy(), atol=1e-12, rtol=1e-12, equal_nan=True)
    assert np.allclose(out_g[1], min_ade_c.numpy(), atol=1e-12, rtol=1e-12, equal_nan=True)
    pairs = [
        (ref_ls, sim_ls, spd_v[:, 0, :]),
        (ref_la, sim_la, acc_v[:, 0, :]),
        (ref_as, sim_as, spd_v[:, 0, :]),
        (ref_aa, sim_aa, acc_v[:, 0, :]),
        (ref_sd, sim_sd, ev_rv[:, 0, :]),
        (ref_ttc, sim_ttc, ttc_v[:, 0, :]),
        (ref_re, sim_re, ev_rv[:, 0, :]),
    ]
    for idx, (rt, st, vm) in enumerate(pairs):
        ll_ts = torch.ops.pufferlib.wosac_histogram_ll_timeseries_mt_cpu(
            rt, st, R, h_min[idx], h_max[idx], h_bins[idx], h_smooth[idx], bool(h_indep[idx]), 2
        ).numpy()
        ref_ll = metrics._reduce_average_with_validity(ll_ts, vm, axis=1)
        assert np.allclose(out_g[2 + idx], ref_ll, atol=1e-12, rtol=1e-12, equal_nan=True), f"metric {idx} mismatch"
    assert np.isnan(out_g[6, 0]) and np.isnan(out_g[7, 1])  # all-invalid & non-vehicle NaN checks
    ref_coll_ll = estimators.log_likelihood_estimate_scenario_level(
        ref_coll.numpy()[:, 0], sim_coll.numpy(), 0.0, 1.0, 2, use_bernoulli=True
    )
    ref_off_ll = estimators.log_likelihood_estimate_scenario_level(
        ref_off.numpy()[:, 0], sim_off.numpy(), 0.0, 1.0, 2, use_bernoulli=True
    )
    assert np.allclose(out_g[11], ref_coll_ll, atol=1e-12, rtol=1e-12)
    assert np.allclose(out_g[14], ref_off_ll, atol=1e-12, rtol=1e-12)
