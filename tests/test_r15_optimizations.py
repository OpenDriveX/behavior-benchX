# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Regression, parity, and edge-case tests for Round 15 (R15) non-model evaluation optimizations."""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np
import pytest
import torch

import pufferlib._C  # noqa: F401


def _write_synthetic_map(
    bin_path: Path,
    unique_map_id: int,
    *,
    num_moving: int = 12,
    num_stationary: int = 6,
    with_roads: bool = True,
    short_goal: bool = False,
) -> None:
    """Create a deterministic synthetic Waymo-style binary map for R15 tests."""
    from pufferlib.ocean.drive.drive import save_map_binary

    t_len = 91
    dt = 0.1
    objs = []
    oid = 1
    for k in range(num_moving):
        lane_y = 0.0 if (k % 2 == 0) else 3.5
        x0 = -15.0 + (k // 2) * 10.0
        vx = 4.5 + 0.25 * (k % 4) + 0.05 * unique_map_id
        # Place some goals close enough that agents reach them mid-episode when short_goal=True
        gx = x0 + (6.0 if (short_goal and k % 3 == 0) else vx * dt * (t_len - 1))
        objs.append(
            {
                "id": oid,
                "type": "vehicle",
                "position": [{"x": x0 + vx * dt * t, "y": lane_y, "z": 0.0} for t in range(t_len)],
                "velocity": [{"x": vx, "y": 0.0, "z": 0.0} for _ in range(t_len)],
                "heading": [0.0 for _ in range(t_len)],
                "valid": [1 for _ in range(t_len)],
                "width": 2.0,
                "length": 4.6,
                "height": 1.6,
                "goalPosition": {"x": gx, "y": lane_y, "z": 0.0},
                "mark_as_expert": False,
            }
        )
        oid += 1

    for k in range(num_stationary):
        sx = -20.0 + k * 8.0
        sy = -5.5 if (k % 2 == 0) else 9.0
        objs.append(
            {
                "id": oid,
                "type": "vehicle",
                "position": [{"x": sx, "y": sy, "z": 0.0} for _ in range(t_len)],
                "velocity": [{"x": 0.0, "y": 0.0, "z": 0.0} for _ in range(t_len)],
                "heading": [0.0 for _ in range(t_len)],
                "valid": [1 for _ in range(t_len)],
                "width": 2.0,
                "length": 4.4,
                "height": 1.5,
                "goalPosition": {"x": sx, "y": sy, "z": 0.0},
                "mark_as_expert": False,
            }
        )
        oid += 1

    roads = []
    if with_roads:
        lane0 = [{"x": -30.0 + 2.0 * i, "y": 0.0, "z": 0.0} for i in range(120)]
        lane1 = [{"x": -30.0 + 2.0 * i, "y": 3.5, "z": 0.0} for i in range(120)]
        edge_b = [{"x": -30.0 + 2.0 * i, "y": -3.2, "z": 0.0} for i in range(120)]
        edge_t = [{"x": -30.0 + 2.0 * i, "y": 6.7, "z": 0.0} for i in range(120)]
        roads = [
            {"id": 100, "type": "lane", "geometry": lane0},
            {"id": 101, "type": "lane", "geometry": lane1},
            {"id": 200, "type": "road_edge", "geometry": edge_b},
            {"id": 201, "type": "road_edge", "geometry": edge_t},
        ]

    map_data = {
        "name": f"r15_test_{unique_map_id}",
        "scenario_id": f"r15_test_{unique_map_id}",
        "sdc_track_index": 0,
        "objects": objs,
        "roads": roads,
        "tl_states": {},
        "metadata": {
            "sdc_track_index": 0,
            "objects_of_interest": [1, 2, 3, 4],
            "tracks_to_predict": [{"track_index": i} for i in range(min(6, len(objs)))],
        },
    }
    save_map_binary(map_data, str(bin_path), unique_map_id=unique_map_id, trajectory_length=t_len)


def test_lazy_3tier_map_asset_and_wosac_skip_metrics_2_bitexact(tmp_path: Path):
    """Verify lazy 3-tier MapAsset and skip_metrics=2 (GOAL_REMOVE/GOAL_STOP) are 0-ULP bit-exact."""
    from pufferlib.ocean.drive import binding
    from pufferlib.ocean.drive.drive import Drive

    split_dir = tmp_path / "validation"
    split_dir.mkdir()
    for i in range(4):
        _write_synthetic_map(
            split_dir / f"map_{i:06d}.bin",
            unique_map_id=i,
            num_moving=12,
            num_stationary=4,
            short_goal=True,
        )

    sim_steps = 81
    for goal_behavior in (2, 3, 4):  # GOAL_STOP, GOAL_REMOVE, GOAL_CONTINUE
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
            goal_behavior=goal_behavior,
            collision_behavior=0,
            offroad_behavior=0,
            max_controlled_agents=-1,
            use_all_maps=True,
            num_workers=4,
        )
        try:
            env.reset()
            na = env.num_agents
            fast_x = np.empty((na, 1, sim_steps), dtype=np.float32)
            fast_y = np.empty((na, 1, sim_steps), dtype=np.float32)
            fast_z = np.empty((na, 1, sim_steps), dtype=np.float32)
            fast_h = np.empty((na, 1, sim_steps), dtype=np.float32)
            fast_id = np.empty((na, 1, sim_steps), dtype=np.int32)
            fast_v = np.empty((na, 1, sim_steps), dtype=bool)
            binding.vec_rollout_c_native(
                env.c_envs, sim_steps, 1, 1, 15.0, 1.0, 1.5, 1.0, 2.0, 0,
                fast_x, fast_y, fast_z, fast_h, fast_id, 4, fast_v,
            )

            # Reference: step via Python env.step (which runs full c_step metrics + Tier 1/2 obs & grid!)
            binding.vec_set_skip_observations(env.c_envs, 0)
            binding.vec_set_skip_metrics(env.c_envs, 0)
            obs0, _ = env.reset()
            assert np.isfinite(obs0).all()
            binding.vec_set_idm_params(env.c_envs, 1.0, 1.5, 1.0, 2.0)
            binding.vec_set_movement_mode(env.c_envs, list(range(na)), 1)
            binding.vec_set_idm_target_velocity(env.c_envs, list(range(na)), 15.0)

            ref_x = np.empty((na, 1, sim_steps), dtype=np.float32)
            ref_y = np.empty((na, 1, sim_steps), dtype=np.float32)
            ref_z = np.empty((na, 1, sim_steps), dtype=np.float32)
            ref_h = np.empty((na, 1, sim_steps), dtype=np.float32)
            zeros_act = np.zeros((na, 2), dtype=np.float32)
            for s in range(sim_steps):
                st = env.get_global_agent_state()
                ref_x[:, 0, s] = st["x"]
                ref_y[:, 0, s] = st["y"]
                ref_z[:, 0, s] = st["z"]
                ref_h[:, 0, s] = st["heading"]
                env.step(zeros_act)

            assert np.array_equal(fast_x, ref_x), f"goal_behavior={goal_behavior} x mismatch"
            assert np.array_equal(fast_y, ref_y), f"goal_behavior={goal_behavior} y mismatch"
            assert np.array_equal(fast_z, ref_z), f"goal_behavior={goal_behavior} z mismatch"
            assert np.array_equal(fast_h, ref_h), f"goal_behavior={goal_behavior} heading mismatch"
        finally:
            env.close()


def test_drive_arena_and_stationary_skip_idm_pdm_bitexact(tmp_path: Path, monkeypatch):
    """Verify BbxWorkerArena reuse and stationary-vs-stationary skip preserve 0-ULP IDM & PDM parity."""
    from pufferlib.evaluation.config import EvaluatorConfig
    from pufferlib.evaluation.evaluator import Evaluator
    from pufferlib.planning.registry import create_ego_planner, create_traffic_controller

    split_dir = tmp_path / "validation"
    split_dir.mkdir()
    for i in range(6):
        _write_synthetic_map(split_dir / f"map_{i:06d}.bin", unique_map_id=i, num_moving=10, num_stationary=8)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(tmp_path))

    for ptype in ("idm", "pdm"):
        raw_cfg = {
            "planner": {"type": ptype, "pdm": {"horizon": 20, "proposal_other": "constant_velocity"}, "idm": {}},
            "traffic": {"type": "idm", "idm": {}},
            "eval": {"episode_length": 91},
        }
        ego_fn = functools.partial(create_ego_planner, raw_cfg)
        other_fn = functools.partial(create_traffic_controller, raw_cfg)

        ev1 = Evaluator(
            EvaluatorConfig(
                split="validation", num_maps=6, map_pool_size=6, episode_length=91,
                goal_behavior=3, num_workers=1, output_dir=str(tmp_path / f"{ptype}_1w"),
                viz=False, env_reward_overrides={"num_maps": 6},
            ),
            ego_fn,
            other_fn,
        )
        ev4 = Evaluator(
            EvaluatorConfig(
                split="validation", num_maps=6, map_pool_size=6, episode_length=91,
                goal_behavior=3, num_workers=4, output_dir=str(tmp_path / f"{ptype}_4w"),
                viz=False, env_reward_overrides={"num_maps": 6},
            ),
            ego_fn,
            other_fn,
        )
        ev1.run(list(range(6)))
        ev4.run(list(range(6)))
        assert len(ev1.all_metrics) == 6
        for m1, m4 in zip(ev1.all_metrics, ev4.all_metrics):
            assert m1.map_id == m4.map_id
            assert m1.total_reward == m4.total_reward
            assert m1.final_goal_distance == m4.final_goal_distance
            assert m1.collision_rate == m4.collision_rate
            assert m1.offroad_rate == m4.offroad_rate
            assert m1.num_steps == m4.num_steps


def test_wosac_exact_bvh_road_edge_and_rh1_heading_collapse():
    """Verify exact BVH road-edge distance (0.0 vs brute-force) and R_h=1 heading collapse on CPU."""
    from pufferlib.ocean.benchmark.map_metric_features import compute_distance_to_road_edge

    rng = np.random.default_rng(2026)
    N, R, T = 12, 8, 25
    cx = torch.from_numpy((rng.normal(0.0, 12.0, size=(N, R, T))).astype(np.float32))
    cy = torch.from_numpy((rng.normal(0.0, 12.0, size=(N, R, T))).astype(np.float32))
    h1 = torch.from_numpy((rng.uniform(-np.pi, np.pi, size=(N, 1, T))).astype(np.float32))
    hR = h1.expand(N, R, T).contiguous()
    valid = torch.from_numpy(rng.random(size=(N, R, T)) > 0.1)
    rv = valid[:, 0, :].contiguous()
    length = torch.full((N,), 4.6, dtype=torch.float32)
    width = torch.full((N,), 2.0, dtype=torch.float32)

    # 1. Exact road-edge BVH vs upstream brute-force reference (open + cyclic + degenerate polylines)
    poly_open = np.stack([np.linspace(-25.0, 25.0, 30), np.full(30, -4.0), np.zeros(30)], axis=-1).astype(np.float32)
    theta = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    poly_cyc = np.stack([18.0 * np.cos(theta), 18.0 * np.sin(theta), np.zeros_like(theta)], axis=-1).astype(np.float32)
    poly_cyc = np.concatenate([poly_cyc, poly_cyc[:1]], axis=0)
    poly_single = np.array([[5.0, 5.0, 0.0]], dtype=np.float32)
    polylines = [poly_open, poly_cyc, poly_single]

    px = torch.from_numpy(np.concatenate([p[:, 0] for p in polylines]).astype(np.float32))
    py = torch.from_numpy(np.concatenate([p[:, 1] for p in polylines]).astype(np.float32))
    pl_lens = torch.tensor([len(p) for p in polylines], dtype=torch.int64)
    pl_offs = torch.tensor([0, len(poly_open), len(poly_open) + len(poly_cyc)], dtype=torch.int64)
    pl_ord = torch.arange(len(polylines), dtype=torch.int64)

    ref_re = compute_distance_to_road_edge(
        center_x=cx[:, 0, :],
        center_y=cy[:, 0, :],
        length=length.unsqueeze(-1),
        width=width.unsqueeze(-1),
        heading=h1[:, 0, :],
        valid=rv,
        polyline_x=px,
        polyline_y=py,
        polyline_lengths=pl_lens,
    )
    # Compare wosac_map_batch_cpu with R_h=1 vs R_h=R and against ref_re on r=0
    ev_idx = torch.arange(N, dtype=torch.int64)
    sd_rh1, so_rh1, rd_rh1, ro_rh1 = torch.ops.pufferlib.wosac_map_batch_cpu(
        cx, cy, h1, cx[:, :1, :], cy[:, :1, :], h1, rv.unsqueeze(1),
        length, width, ev_idx, ev_idx, torch.tensor([0]), torch.tensor([N]),
        px, py, pl_lens, pl_offs, pl_ord, torch.tensor([0]), torch.tensor([len(polylines)]),
        R, 1e-2, 0.0, 2,
    )
    sd_rhR, so_rhR, rd_rhR, ro_rhR = torch.ops.pufferlib.wosac_map_batch_cpu(
        cx, cy, hR, cx[:, :1, :], cy[:, :1, :], h1, rv.unsqueeze(1),
        length, width, ev_idx, ev_idx, torch.tensor([0]), torch.tensor([N]),
        px, py, pl_lens, pl_offs, pl_ord, torch.tensor([0]), torch.tensor([len(polylines)]),
        R, 1e-2, 0.0, 2,
    )
    assert torch.equal(sd_rh1, sd_rhR)
    assert torch.equal(so_rh1, so_rhR)
    assert torch.equal(rd_rh1, rd_rhR)
    assert torch.equal(ro_rh1, ro_rhR)
    assert torch.allclose(rd_rh1[:, 0, :], ref_re, atol=1e-6, rtol=1e-6)

    # 2. Interaction R_h=1 heading collapse exact parity vs R_h=R
    ag_ord = torch.arange(N, dtype=torch.int64)
    d1, c1, t1 = torch.ops.pufferlib.wosac_interaction_batch_cpu(
        cx, cy, h1, valid, length, width, ag_ord, torch.tensor([0]), torch.tensor([N]),
        ev_idx, rv, N, R, 0.7, 0.1, 2,
    )
    dR, cR, tR = torch.ops.pufferlib.wosac_interaction_batch_cpu(
        cx, cy, hR, valid, length, width, ag_ord, torch.tensor([0]), torch.tensor([N]),
        ev_idx, rv, N, R, 0.7, 0.1, 2,
    )
    assert torch.equal(d1, dR)
    assert torch.equal(c1, cR)
    assert torch.equal(t1, tR)


def test_smart_stage1_mt_pop_once_and_3slab_collate(tmp_path: Path):
    """Verify MT stage-1 dataset prep, pop-once lookahead non-caching, error isolation, and 3-slab Batch."""
    from pufferlib.prediction.dataset import WaymoBinaryDataset
    from pufferlib.prediction.smart.graph_data import Batch

    split_dir = tmp_path / "maps"
    split_dir.mkdir()
    for i in range(10):
        _write_synthetic_map(
            split_dir / f"map_{i:06d}.bin",
            unique_map_id=i,
            num_moving=8 + (i % 4),
            num_stationary=2,
            with_roads=(i != 3),  # map 3 has empty roads edge case
        )

    # 1. Corrupt-file error isolation in prepare_scenarios_stage1_cpu
    bad_file = split_dir / "corrupt.bin"
    bad_file.write_bytes(b"not-a-valid-binary-map")
    stage1_out = torch.ops.pufferlib.prepare_scenarios_stage1_cpu(
        [str(split_dir / "map_000000.bin"), str(bad_file), str(split_dir / "map_000003.bin")],
        91, 11, 5, -1, 2,
    )
    ok_mask = stage1_out[-1]
    assert ok_mask.tolist() == [True, False, True]
    bad_file.unlink()

    # 2. Sequential pop-once lookahead vs reverse-order single-item parity (including max_agents cap)
    for max_ag in (-1, 6):
        ds_seq = WaymoBinaryDataset(str(split_dir), max_agents=max_ag, num_workers=4)
        ds_ref = WaymoBinaryDataset(str(split_dir), max_agents=max_ag, num_workers=1)
        seq_items = [ds_seq[i] for i in range(len(ds_seq))]
        assert len(ds_seq._prefetch_buf) == 0, "Pop-once prefetch buffer must be empty after sequential scan"

        # Reverse order never triggers sequential lookahead -> pure single-item reference
        ref_items = [ds_ref[i] for i in reversed(range(len(ds_ref)))][::-1]
        assert len(ds_ref._prefetch_buf) == 0

        for idx, (a, b) in enumerate(zip(seq_items, ref_items)):
            for store_k in ("agent", "pt_token"):
                for k, va in a[store_k].items():
                    vb = b[store_k][k]
                    if isinstance(va, torch.Tensor):
                        assert torch.equal(va, vb), f"max_ag={max_ag} map={idx} {store_k}.{k} mismatch"

        # Non-sequential jump immediately clears ephemeral lookahead buffer
        _ = ds_seq[0]
        _ = ds_seq[1]
        assert len(ds_seq._prefetch_buf) > 0
        _ = ds_seq[7]
        assert len(ds_seq._prefetch_buf) == 0

    # 3. 3-slab Batch.from_data_list parity vs manual concat + clone mutation isolation
    ds = WaymoBinaryDataset(str(split_dir), num_workers=2)
    items = ds.load_batch(list(range(len(ds))))
    batch = Batch.from_data_list(items)
    assert batch.num_graphs == len(items)
    for store_k in ("agent", "pt_token"):
        for k in items[0][store_k]:
            vals = [it[store_k][k] for it in items]
            if isinstance(vals[0], torch.Tensor):
                ref_cat = torch.cat(vals, dim=0)
                assert torch.equal(batch[store_k][k], ref_cat), f"3-slab Batch mismatch on {store_k}.{k}"

    cloned = batch.clone()
    orig_pos0 = batch["agent"]["position"][0, 0, 0].item()
    cloned["agent"]["position"].fill_(-999.0)
    assert batch["agent"]["position"][0, 0, 0].item() == orig_pos0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_wosac_cuda_h2d_copy_rh1_and_fp64_disp_parity():
    """Verify wosac_h2d_copy_cuda (small + >=4MB chunked), R_h=1 CUDA ops, and <=1e-15 FP64 disp parity."""
    torch.manual_seed(17)
    # 1. wosac_h2d_copy_cuda on small, >=4MB chunked, int64, bool, and non-contiguous slices
    for t in (
        torch.randn(1024, 16, dtype=torch.float32),
        torch.randn(2_500_000, dtype=torch.float32),  # 10 MB -> exercises chunked pinned staging!
        torch.randint(-100, 100, (1_500_000,), dtype=torch.int64),
        torch.randint(0, 2, (500_000,), dtype=torch.bool),
        torch.randn(256, 64, dtype=torch.float32)[:, ::2],  # non-contiguous
    ):
        g = torch.ops.pufferlib.wosac_h2d_copy_cuda(t, 0, 2)
        assert g.is_cuda and g.dtype == t.dtype and g.shape == t.shape
        assert torch.equal(g.cpu(), t)

    # 2. Exact FP64 disp (<= 1e-15 vs CPU) + R_h=1 CUDA interaction & map parity
    N, E, R, T = 24, 14, 16, 81
    sx = torch.randn(N, R, T, dtype=torch.float32) * 15.0
    sy = torch.randn(N, R, T, dtype=torch.float32) * 15.0
    sh1 = torch.rand(N, 1, T, dtype=torch.float32) * 6.28 - 3.14
    shR = sh1.expand(N, R, T).contiguous()
    rx = torch.randn(N, 1, T, dtype=torch.float32) * 15.0
    ry = torch.randn(N, 1, T, dtype=torch.float32) * 15.0
    rh = torch.rand(N, 1, T, dtype=torch.float32) * 6.28 - 3.14
    rv = torch.rand(N, 1, T) > 0.1
    ev_idx = torch.arange(E, dtype=torch.int64)
    is_veh = torch.ones(E, dtype=torch.bool)
    length = torch.full((N,), 4.5, dtype=torch.float32)
    width = torch.full((N,), 2.0, dtype=torch.float32)
    ag_ord = torch.arange(N, dtype=torch.int64)
    ev2res = torch.full((N,), -1, dtype=torch.int64)
    ev2res[:E] = ev_idx

    d1_g, c1_g, t1_g = torch.ops.pufferlib.wosac_interaction_batch_cuda(
        sx.cuda(), sy.cuda(), sh1.cuda(), torch.empty((0,), dtype=torch.bool, device="cuda"),
        length.cuda(), width.cuda(), ag_ord.cuda(),
        torch.tensor([0], device="cuda"), torch.tensor([N], device="cuda"),
        ev2res.cuda(), rv[:, 0, :].cuda(), E, R, 0.7, 0.1, True,
    )
    dR_g, cR_g, tR_g = torch.ops.pufferlib.wosac_interaction_batch_cuda(
        sx.cuda(), sy.cuda(), shR.cuda(), torch.empty((0,), dtype=torch.bool, device="cuda"),
        length.cuda(), width.cuda(), ag_ord.cuda(),
        torch.tensor([0], device="cuda"), torch.tensor([N], device="cuda"),
        ev2res.cuda(), rv[:, 0, :].cuda(), E, R, 0.7, 0.1, True,
    )
    assert torch.equal(d1_g, dR_g) and torch.equal(c1_g, cR_g) and torch.equal(t1_g, tR_g)

    ade_c, min_ade_c = torch.ops.pufferlib.wosac_displacement_error_mt_cpu(sx, sy, rx, ry, rv, ev_idx, R, 2)
    zeros_ert = torch.zeros((E, R, T), dtype=torch.float32, device="cuda")
    zeros_e1t = torch.zeros((E, 1, T), dtype=torch.float32, device="cuda")
    zeros_er = torch.zeros((E, R), dtype=torch.bool, device="cuda")
    zeros_e1 = torch.zeros((E, 1), dtype=torch.bool, device="cuda")
    out_g = torch.ops.pufferlib.wosac_kin_disp_hist_reduce_cuda(
        sx.cuda(), sy.cuda(), sh1.cuda(), rx.cuda(), ry.cuda(), rh.cuda(), rv.cuda(),
        ev_idx.cuda(), is_veh.cuda(),
        zeros_ert, zeros_e1t, zeros_ert, zeros_e1t, zeros_ert, zeros_e1t,
        zeros_er, zeros_e1, zeros_er, zeros_e1,
        R, R, 0.1,
        [0.0, -10.0, -2.0, -5.0, -5.0, 0.0, -5.0],
        [30.0, 10.0, 2.0, 5.0, 20.0, 5.0, 10.0],
        [30, 40, 20, 25, 30, 20, 25],
        [0.1] * 7,
        [1, 1, 1, 1, 0, 1, 0],
    ).cpu()
    assert torch.allclose(out_g[0], ade_c, atol=1e-14, rtol=1e-14, equal_nan=True)
    assert torch.allclose(out_g[1], min_ade_c, atol=1e-14, rtol=1e-14, equal_nan=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_smart_cuda_fused_fourier_all_krvr_and_t0_edges_parity(tmp_path: Path):
    """Verify single-kernel fused Fourier bs-invariance, float4-sW KRVR attention, smart_t0_edges_cuda, and 3-slab H2D."""
    from pufferlib.prediction.dataset import WaymoBinaryDataset
    from pufferlib.prediction.smart.attention_layer import AttentionLayer
    from pufferlib.prediction.smart.fourier_embedding import FourierEmbedding
    from pufferlib.prediction.smart.graph_data import Batch

    torch.manual_seed(31)
    # 1. fused_fourier_all_f64_h64_kernel: exact 0.0 batch-size invariance across tail chunk (32768 + 642)
    for D in (2, 3, 4):
        fe = FourierEmbedding(input_dim=D, hidden_dim=64, num_freq_bands=64).cuda().eval()
        c_big = torch.randn(32768 + 642, D, device="cuda")
        with torch.no_grad():
            out_big = fe(continuous_inputs=c_big)
            out_tail = fe(continuous_inputs=c_big[32768:])
        assert torch.equal(out_big[32768:], out_tail), f"Fourier D={D} not batch-size invariant!"
        with torch.enable_grad():
            ref_tail = fe(continuous_inputs=c_big[32768:]).detach()
        assert torch.allclose(out_tail, ref_tail, atol=2e-5, rtol=1e-4)

    # 2. csr_graph_attn_subwarp8_fused_krvr_k64_kernel across varied degrees (0, 1, 7, 8, 9, 25)
    layer = AttentionLayer(hidden_dim=64, num_heads=4, head_dim=8, dropout=0.0, bipartite=False, has_pos_emb=True).cuda().eval()
    N = 64
    degs = [0, 1, 7, 8, 9, 25] + [12] * (N - 6)
    src_list, dst_list = [], []
    for d_i, deg in enumerate(degs):
        if deg > 0:
            src_list.append(torch.randint(0, N, (deg,), device="cuda", dtype=torch.int64))
            dst_list.append(torch.full((deg,), d_i, device="cuda", dtype=torch.int64))
    edge_index = torch.stack([torch.cat(src_list), torch.cat(dst_list)], dim=0)
    x = torch.randn(N, 64, device="cuda")
    r = torch.randn(edge_index.size(1), 64, device="cuda")
    with torch.enable_grad():
        ref = layer(x.detach().clone(), r.detach().clone(), edge_index).detach()
    with torch.no_grad():
        dst_ptr, src_s, perm = torch.ops.pufferlib.build_csr_cuda(edge_index, N)
        w = layer.pack_eval_weights(mode="self", zeros_hd=torch.zeros(32, device="cuda"))
        fast, _ = torch.ops.pufferlib.smart_attn_layer_eval(
            x, None, None, r.index_select(0, perm), dst_ptr, src_s, w, 4, 8, 8 ** -0.5, True, True, False
        )
    assert torch.allclose(fast, ref, atol=2e-5, rtol=1e-4)

    # 3. smart_t0_edges_cuda valid output shapes & empty N=0 safety
    N_a, H_tok, N_pl = 16, 3, 24
    mask_h = torch.ones((N_a, H_tok), dtype=torch.bool, device="cuda")
    pos_h = torch.randn((N_a, H_tok, 2), dtype=torch.float32, device="cuda") * 8.0
    head_h = torch.rand((N_a, H_tok), dtype=torch.float32, device="cuda") * 6.28 - 3.14
    head_vec_h = torch.stack([head_h.cos(), head_h.sin()], dim=-1).contiguous()
    pos_pl = torch.randn((N_pl, 2), dtype=torch.float32, device="cuda") * 8.0
    orient_pl = torch.rand((N_pl,), dtype=torch.float32, device="cuda") * 6.28 - 3.14
    ptr_a = torch.tensor([0, 8, N_a], dtype=torch.int64, device="cuda")
    ptr_pl = torch.tensor([0, 12, N_pl], dtype=torch.int64, device="cuda")
    outs = torch.ops.pufferlib.smart_t0_edges_cuda(
        mask_h, pos_h, head_h, head_vec_h, pos_pl, orient_pl, ptr_a, ptr_pl,
        3, 25.0, 16, 25.0, 16,
    )
    assert len(outs) == 9
    assert outs[0].shape == (N_a * H_tok + 1,) and outs[3].shape == (N_a * H_tok + 1,) and outs[6].shape == (N_a * H_tok + 1,)
    # Empty N_a=0 safety
    outs_empty = torch.ops.pufferlib.smart_t0_edges_cuda(
        mask_h[:0], pos_h[:0], head_h[:0], head_vec_h[:0], pos_pl[:0], orient_pl[:0],
        torch.tensor([0], dtype=torch.int64, device="cuda"),
        torch.tensor([0], dtype=torch.int64, device="cuda"),
        3, 25.0, 16, 25.0, 16,
    )
    assert outs_empty[1].numel() == 0 and outs_empty[4].numel() == 0 and outs_empty[7].numel() == 0

    # 4. 3-slab Batch.to("cuda") + pin_memory parity (including >=4MB slab H2D path)
    split_dir = tmp_path / "gpu_maps"
    split_dir.mkdir()
    for i in range(4):
        _write_synthetic_map(split_dir / f"map_{i:06d}.bin", unique_map_id=i, num_moving=16, num_stationary=4)
    ds = WaymoBinaryDataset(str(split_dir), num_workers=2)
    b_cpu = Batch.from_data_list([ds[i] for i in range(4)])
    b_ref = b_cpu.clone()
    b_pin = b_cpu.pin_memory()
    b_gpu = b_pin.to("cuda")
    for store_k in ("agent", "pt_token"):
        for k, vc in b_ref[store_k].items():
            if isinstance(vc, torch.Tensor):
                vg = b_gpu[store_k][k]
                assert vg.is_cuda and torch.equal(vg.cpu(), vc)


def test_r15_audit_unwrap_rollout_array_reversed_and_strided_views():
    """Verify _unwrap_rollout_array never returns unreversed base on reversed/strided views."""
    from pufferlib.ocean.benchmark.evaluator import WOSACEvaluator, _unwrap_rollout_array

    rng = np.random.default_rng(123)
    base = rng.normal(0.0, 5.0, size=(4, 1, 21)).astype(np.float32)
    bcast = np.broadcast_to(base, (4, 8, 21))

    # 1. Standard broadcast_to view unwraps zero-copy to base
    u_ok, col_ok = _unwrap_rollout_array(bcast, dtype=np.float32)
    assert col_ok and u_ok is base

    # 2. Reversed axis-0 and axis-2 views must materialize reversed values, NOT return base!
    rev0 = bcast[::-1]
    u_rev0, col_rev0 = _unwrap_rollout_array(rev0, dtype=np.float32)
    assert col_rev0 and u_rev0 is not base
    assert np.array_equal(u_rev0, base[::-1])

    rev2 = bcast[:, :, ::-1]
    u_rev2, col_rev2 = _unwrap_rollout_array(rev2, dtype=np.float32)
    assert col_rev2 and u_rev2 is not base
    assert np.array_equal(u_rev2, base[:, :, ::-1])

    # 3. End-to-end WOSACEvaluator.compute_metrics parity on reversed broadcast view vs copy
    ev = WOSACEvaluator({"train": {"device": "cpu"}, "eval": {"num_workers": 1, "wosac_num_rollouts": 4}})
    T = 21
    base_x = rng.normal(0.0, 5.0, size=(4, 1, T)).astype(np.float32)
    base_y = rng.normal(0.0, 5.0, size=(4, 1, T)).astype(np.float32)
    base_z = np.zeros((4, 1, T), dtype=np.float32)
    base_h = rng.uniform(-np.pi, np.pi, size=(4, 1, T)).astype(np.float32)
    base_id = np.arange(4, dtype=np.int32)[:, None, None] * np.ones((1, 1, T), dtype=np.int32)
    rev_x = np.broadcast_to(base_x, (4, 4, T))[::-1]
    rev_y = np.broadcast_to(base_y, (4, 4, T))[::-1]
    rev_z = np.broadcast_to(base_z, (4, 4, T))[::-1]
    rev_h = np.broadcast_to(base_h, (4, 4, T))[::-1]
    sim_id = np.broadcast_to(base_id, (4, 4, T))
    gt = {
        "x": base_x.copy(),
        "y": base_y.copy(),
        "z": base_z.copy(),
        "heading": base_h.copy(),
        "id": base_id[:, 0, 0:1].copy(),
        "scenario_id": np.zeros((4, 1), dtype=np.int64),
        "valid": np.ones((4, 1, T), dtype=bool),
        "is_vehicle": np.ones((4, 1), dtype=bool),
    }
    sim_view = {"x": rev_x, "y": rev_y, "z": rev_z, "heading": rev_h, "id": sim_id}
    sim_copy = {k: v.copy() for k, v in sim_view.items()}
    ag_state = {"length": np.full((4, 1), 4.5, dtype=np.float32), "width": np.full((4, 1), 2.0, dtype=np.float32)}
    re_polys = {
        "x": np.array([-30.0, 30.0], dtype=np.float32),
        "y": np.array([-10.0, -10.0], dtype=np.float32),
        "lengths": np.array([2], dtype=np.int64),
        "scenario_id": np.array([0], dtype=np.int64),
    }
    df_view = ev.compute_metrics(gt, sim_view, ag_state, re_polys)
    df_copy = ev.compute_metrics(gt, sim_copy, ag_state, re_polys)
    assert df_copy["ade"].iloc[0] > 1.0
    assert np.isclose(df_view["ade"].iloc[0], df_copy["ade"].iloc[0], atol=1e-12, rtol=1e-12)
    assert np.isclose(
        df_view["realism_meta_score"].iloc[0], df_copy["realism_meta_score"].iloc[0], atol=1e-12, rtol=1e-12
    )


def test_r15_audit_fallback_non_123_agent_type_and_nan_pred_sort(tmp_path: Path):
    """Verify non-(1,2,3) fallback agents match _getitem_single with zero uninitialized memory, and NaN pred sort is safe."""
    import struct

    from pufferlib.prediction.dataset import WaymoBinaryDataset

    split_dir = tmp_path / "fallback_maps"
    split_dir.mkdir()
    for idx, raw_type in enumerate((0, 4)):
        p = split_dir / f"map_{idx:06d}.bin"
        _write_synthetic_map(p, unique_map_id=idx, num_moving=1, num_stationary=0, with_roads=True)
        # Binary header layout (save_map_binary):
        # sdc_idx(4) + n_tracks(4) + tracks(4*n_tracks) + num_objs(4) + num_roads(4) + obj0[map_id(4), obj_type(4), ...]
        raw = bytearray(p.read_bytes())
        n_tracks = struct.unpack_from("<i", raw, 4)[0]
        obj0_type_off = 4 + 4 + 4 * n_tracks + 4 + 4 + 4
        assert struct.unpack_from("<i", raw, obj0_type_off)[0] == 1
        struct.pack_into("<i", raw, obj0_type_off, raw_type)
        p.write_bytes(bytes(raw))

    ds = WaymoBinaryDataset(str(split_dir), num_workers=2)
    ref0 = ds._getitem_single(0)
    ref1 = ds._getitem_single(1)
    assert int(ref0["agent"]["type"][0].item()) == -1
    assert int(ref1["agent"]["type"][0].item()) == 3

    batched = ds.load_batch([0, 1], num_workers=2)
    for b_idx, (got, ref) in enumerate(zip(batched, (ref0, ref1))):
        tidx = got["agent"]["token_idx"]
        assert int(tidx.min().item()) >= 0 and int(tidx.max().item()) < 2048, f"OOB token_idx in map {b_idx}: {tidx}"
        assert torch.equal(tidx, ref["agent"]["token_idx"])
        assert torch.equal(got["agent"]["token_pos"], ref["agent"]["token_pos"])
        assert torch.equal(got["agent"]["token_heading"], ref["agent"]["token_heading"])

    # NaN distance strict-weak-ordering safety in finalize_agent_metadata_cpu (pred_cnt > 32)
    N_nan, T_nan = 45, 91
    pos = torch.randn(N_nan, T_nan, 2, dtype=torch.float32)
    pos[5:12, 10, :] = float("nan")
    vm = torch.ones(N_nan, T_nan, dtype=torch.bool)
    cp = torch.zeros(2, dtype=torch.float32)
    tv, cat = torch.ops.pufferlib.finalize_agent_metadata_cpu(pos.clone(), vm, cp, 0, 11, 5, 32)
    assert tv.shape == (N_nan, 18)
    assert int(cat[0].item()) == 5
    assert int((cat == 3).sum().item()) == 32
    assert (cat[5:12] == 0).all(), "NaN-distance candidates must sort after finite candidates"


def test_r15_audit_batch_autograd_and_discrete_pdm(tmp_path: Path, monkeypatch):
    """Verify Batch.from_data_list/clone/to preserve autograd and discrete PDM never uses continuous-only bg fast path."""
    from pufferlib.evaluation.config import EvaluatorConfig
    from pufferlib.evaluation.evaluator import Evaluator
    from pufferlib.planning.registry import create_ego_planner, create_traffic_controller
    from pufferlib.prediction.smart.graph_data import Batch, HeteroData

    # 1. Batch.from_data_list + clone autograd preservation
    x0 = torch.randn(4, 3, requires_grad=True)
    x1 = torch.randn(5, 3, requires_grad=True)
    d0, d1 = HeteroData(), HeteroData()
    d0["agent"] = {"x": x0, "pos": torch.randn(4, 2), "num_nodes": 4}
    d1["agent"] = {"x": x1, "pos": torch.randn(5, 2), "num_nodes": 5}
    b = Batch.from_data_list([d0, d1])
    assert b["agent"]["x"].requires_grad
    b["agent"]["x"].sum().backward()
    assert x0.grad is not None and torch.equal(x0.grad, torch.ones_like(x0))
    assert x1.grad is not None and torch.equal(x1.grad, torch.ones_like(x1))

    # Detached-then-requires_grad slab view must also survive clone() and to("cpu")
    b["agent"]["pos"] = b["agent"]["pos"].detach().requires_grad_(True)
    bc = b.clone()
    assert bc["agent"]["pos"].requires_grad
    bc["agent"]["pos"].sum().backward()
    assert b["agent"]["pos"].grad is not None and torch.equal(b["agent"]["pos"].grad, torch.ones_like(b["agent"]["pos"]))

    # 2. Discrete-action PDM parity (1w vs 2w with stationary agents starting at vx=0, vy=0)
    split_dir = tmp_path / "validation"
    split_dir.mkdir()
    for i in range(4):
        _write_synthetic_map(split_dir / f"map_{i:06d}.bin", unique_map_id=i, num_moving=6, num_stationary=6)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(tmp_path))

    raw_cfg = {
        "planner": {"type": "pdm", "pdm": {"horizon": 15, "proposal_other": "constant_velocity"}},
        "traffic": {"type": "idm", "idm": {}},
        "eval": {"episode_length": 40},
    }
    ego_fn = functools.partial(create_ego_planner, raw_cfg)
    other_fn = functools.partial(create_traffic_controller, raw_cfg)
    ev1 = Evaluator(
        EvaluatorConfig(
            split="validation", num_maps=4, map_pool_size=4, episode_length=40,
            goal_behavior=3, num_workers=1, output_dir=str(tmp_path / "disc_1w"),
            viz=False, env_reward_overrides={"num_maps": 4, "action_type": "discrete"},
        ),
        ego_fn,
        other_fn,
    )
    ev2 = Evaluator(
        EvaluatorConfig(
            split="validation", num_maps=4, map_pool_size=4, episode_length=40,
            goal_behavior=3, num_workers=2, output_dir=str(tmp_path / "disc_2w"),
            viz=False, env_reward_overrides={"num_maps": 4, "action_type": "discrete"},
        ),
        ego_fn,
        other_fn,
    )
    ev1.run(list(range(4)))
    ev2.run(list(range(4)))
    assert len(ev1.all_metrics) == 4
    for m1, m2 in zip(ev1.all_metrics, ev2.all_metrics):
        assert m1.total_reward == m2.total_reward
        assert m1.collision_rate == m2.collision_rate
        assert m1.offroad_rate == m2.offroad_rate


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_r15_audit_cuda_alignment_shape_checks_and_autograd():
    """Verify 4B-misaligned Fourier slices, smart_t0_edges/WOSAC CUDA TORCH_CHECKs, and CUDA Batch.to autograd."""
    from pufferlib.prediction.smart.fourier_embedding import FourierEmbedding
    from pufferlib.prediction.smart.graph_data import Batch, HeteroData

    torch.manual_seed(99)
    # 1. Misaligned 4B-offset contiguous views into fourier_embed_eval_cuda must not crash
    D, F, H, N = 3, 64, 64, 96
    fe = FourierEmbedding(input_dim=D, hidden_dim=H, num_freq_bands=F).cuda().eval()
    c_in = torch.randn(N, D, device="cuda")
    args = list(fe.pack_eval_cuda_args())
    ref_out = torch.ops.pufferlib.fourier_embed_eval_cuda(c_in, *args)

    def _misalign(t: torch.Tensor) -> torch.Tensor:
        flat = t.contiguous().view(-1)
        buf = torch.empty(flat.numel() + 1, dtype=t.dtype, device=t.device)
        buf[1:].copy_(flat)
        view = buf[1:].view(t.shape)
        assert (view.data_ptr() & 15) != 0
        return view

    # Misalign b0 (idx 2), ln_w (3), ln_b (4), b1_sum (7), out_ln_w (8), out_ln_b (9), out_b (12)
    bad_args = list(args)
    for idx in (2, 3, 4, 7, 8, 9, 12):
        bad_args[idx] = _misalign(args[idx])
    mis_out = torch.ops.pufferlib.fourier_embed_eval_cuda(c_in, *bad_args)
    assert torch.allclose(mis_out, ref_out, atol=1e-5, rtol=1e-5)

    # 2. smart_t0_edges_cuda shape/bounds TORCH_CHECKs
    mask_h = torch.ones((8, 3), dtype=torch.bool, device="cuda")
    pos_h = torch.randn((8, 3, 2), dtype=torch.float32, device="cuda")
    head_h = torch.zeros((8, 3), dtype=torch.float32, device="cuda")
    head_vec_h = torch.ones((8, 3, 2), dtype=torch.float32, device="cuda")
    pos_pl = torch.randn((10, 2), dtype=torch.float32, device="cuda")
    orient_pl = torch.zeros((10,), dtype=torch.float32, device="cuda")
    ptr_a = torch.tensor([0, 8], dtype=torch.int64, device="cuda")
    ptr_p = torch.tensor([0, 10], dtype=torch.int64, device="cuda")
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.smart_t0_edges_cuda(
            mask_h[:4], pos_h, head_h, head_vec_h, pos_pl, orient_pl, ptr_a, ptr_p, 3, 25.0, 16, 25.0, 16
        )
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.smart_t0_edges_cuda(
            mask_h, pos_h, head_h, head_vec_h, pos_pl, orient_pl[:5], ptr_a, ptr_p, 3, 25.0, 16, 25.0, 16
        )
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.smart_t0_edges_cuda(
            mask_h, pos_h, head_h, head_vec_h, pos_pl, orient_pl, ptr_a, ptr_p[:1], 3, 25.0, 16, 25.0, 16
        )

    # 3. CUDA WOSAC ops reject mismatched R_h=2 (neither R_full nor 1) and R_use > R_full
    Nw, Rw, Tw = 6, 8, 12
    sx = torch.randn((Nw, Rw, Tw), device="cuda")
    sy = torch.randn((Nw, Rw, Tw), device="cuda")
    sh_bad = torch.randn((Nw, 2, Tw), device="cuda")
    rx = torch.randn((Nw, 1, Tw), device="cuda")
    ry = torch.randn((Nw, 1, Tw), device="cuda")
    rh = torch.randn((Nw, 1, Tw), device="cuda")
    rv = torch.ones((Nw, 1, Tw), dtype=torch.bool, device="cuda")
    lw = torch.full((Nw,), 4.5, device="cuda")
    ag_ord = torch.arange(Nw, dtype=torch.int64, device="cuda")
    ev2res = torch.arange(Nw, dtype=torch.int64, device="cuda")
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.wosac_interaction_batch_cuda(
            sx, sy, sh_bad, torch.empty((0,), dtype=torch.bool, device="cuda"),
            lw, lw, ag_ord, torch.tensor([0], device="cuda"), torch.tensor([Nw], device="cuda"),
            ev2res, rv[:, 0, :], Nw, Rw, 0.7, 0.1, False,
        )
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.wosac_interaction_batch_cuda(
            sx, sy, sx, torch.empty((0,), dtype=torch.bool, device="cuda"),
            lw, lw, ag_ord, torch.tensor([0], device="cuda"), torch.tensor([Nw], device="cuda"),
            ev2res, rv[:, 0, :], Nw, Rw + 1, 0.7, 0.1, False,
        )
    z0_i32 = torch.zeros((1,), dtype=torch.int32, device="cuda")
    e0_f32 = torch.empty((0,), dtype=torch.float32, device="cuda")
    e0_i32 = torch.empty((0,), dtype=torch.int32, device="cuda")
    e0_u8 = torch.empty((0,), dtype=torch.uint8, device="cuda")
    e0_aabb = torch.empty((0, 4), dtype=torch.float32, device="cuda")
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.wosac_map_batch_cuda(
            sx, sy, sh_bad, rx, ry, rh, rv, lw, lw, ag_ord,
            torch.zeros((Nw,), dtype=torch.int32, device="cuda"),
            z0_i32, z0_i32, z0_i32, z0_i32,
            e0_f32, e0_f32, e0_f32, e0_f32, e0_f32, e0_i32, e0_i32, e0_u8, e0_aabb,
            Rw, 0.0,
        )
    z_ert = torch.zeros((Nw, Rw, Tw), dtype=torch.float32, device="cuda")
    z_e1t = torch.zeros((Nw, 1, Tw), dtype=torch.float32, device="cuda")
    z_er = torch.zeros((Nw, Rw), dtype=torch.bool, device="cuda")
    z_e1 = torch.zeros((Nw, 1), dtype=torch.bool, device="cuda")
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.wosac_kin_disp_hist_reduce_cuda(
            sx, sy, sh_bad, rx, ry, rh, rv, ag_ord, torch.ones((Nw,), dtype=torch.bool, device="cuda"),
            z_ert, z_e1t, z_ert, z_e1t, z_ert, z_e1t, z_er, z_e1, z_er, z_e1,
            Rw, Rw, 0.1, [0.0] * 7, [10.0] * 7, [10] * 7, [0.1] * 7, [1] * 7,
        )

    # 4. Batch.to("cuda") preserves autograd even for >=4 MiB tensors & >=4 MiB slabs (skips wosac_h2d_copy_cuda)
    big0 = torch.randn(600_000, 2, requires_grad=True)
    big1 = torch.randn(600_000, 2, requires_grad=True)
    hd0, hd1 = HeteroData(), HeteroData()
    hd0["agent"] = {"x": big0, "num_nodes": 600_000}
    hd1["agent"] = {"x": big1, "num_nodes": 600_000}
    bg = Batch.from_data_list([hd0, hd1]).to("cuda")
    assert bg["agent"]["x"].is_cuda and bg["agent"]["x"].requires_grad
    bg["agent"]["x"].sum().backward()
    assert big0.grad is not None and big1.grad is not None
    assert torch.equal(big0.grad, torch.ones_like(big0))
    assert torch.equal(big1.grad, torch.ones_like(big1))

    # Also verify >=4 MiB slab with requires_grad=True survives Batch.to("cuda")
    s_grad = torch.randn(1_200_000, requires_grad=True)
    b_slab = Batch(
        stores={"agent": {"x": s_grad}},
        num_graphs=2,
        slice_dict={"agent": {}},
        max_graph_nodes={"agent": 600_000},
        slabs=(s_grad, torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.bool)),
    )
    b_slab.to("cuda")
    assert b_slab["agent"]["x"].is_cuda and b_slab["agent"]["x"].requires_grad
    b_slab["agent"]["x"].sum().backward()
    assert s_grad.grad is not None and torch.equal(s_grad.grad, torch.ones_like(s_grad))

    # 5. Misaligned 4B-offset contiguous views into smart_decoder_rollout_cuda (cat_sum + Fourier weights)
    N_r, H_tok, num_rec, shift, V, M_pl, n_lay = 8, 3, 2, 5, 16, 10, 1
    T_r = H_tok + num_rec
    hq0 = torch.randn((N_r, 64), device="cuda")
    kv_t = [torch.zeros((N_r, T_r, 64), device="cuda") for _ in range(n_lay)]
    pt2a_kv = [torch.randn((M_pl, 64), device="cuda") for _ in range(n_lay)]
    traj_buf = torch.randn((3, V, shift + 1, 4, 2), device="cuda") * 0.1
    all_tok_embs = torch.randn((3, V, 64), device="cuda")
    ag_types = torch.zeros((N_r,), dtype=torch.int64, device="cuda")
    cat_sum = torch.randn((N_r, 64), device="cuda")
    mask_r = torch.ones((N_r, T_r), dtype=torch.bool, device="cuda")
    pos_a = torch.randn((N_r, T_r, 2), device="cuda") * 5.0
    head_a = torch.zeros((N_r, T_r), device="cuda")
    hvec_a = torch.stack([head_a.cos(), head_a.sin()], dim=-1).contiguous()
    pos_pl_r = torch.randn((M_pl, 2), device="cuda") * 5.0
    orient_pl_r = torch.zeros((M_pl,), device="cuda")
    ptr_ar = torch.tensor([0, N_r], dtype=torch.int64, device="cuda")
    ptr_pr = torch.tensor([0, M_pl], dtype=torch.int64, device="cuda")
    from pufferlib.prediction.smart.attention_layer import AttentionLayer

    attn_t = AttentionLayer(64, 4, 8, dropout=0.0, bipartite=False, has_pos_emb=True).cuda().eval()
    attn_a = AttentionLayer(64, 4, 8, dropout=0.0, bipartite=False, has_pos_emb=True).cuda().eval()
    attn_p = AttentionLayer(64, 4, 8, dropout=0.0, bipartite=True, has_pos_emb=True).cuda().eval()
    z32 = torch.zeros(32, device="cuda")
    all_w = (
        list(attn_t.pack_eval_weights(mode="temporal", zeros_hd=z32))
        + list(attn_p.pack_eval_weights(mode="cross", zeros_hd=z32))
        + list(attn_a.pack_eval_weights(mode="self", zeros_hd=z32))
    )
    fe_t = FourierEmbedding(4, 64, 64).cuda().eval()
    fe_a = FourierEmbedding(3, 64, 64).cuda().eval()
    fe_p = FourierEmbedding(3, 64, 64).cuda().eval()
    fe_x = FourierEmbedding(2, 64, 64).cuda().eval()

    def _pack_f(m: FourierEmbedding):
        a = list(m.pack_eval_cuda_args())
        return [a[0], a[1], a[2], a[3], a[4], a[6], a[7], a[8], a[9], a[11], a[12]], [a[5], a[10]]

    rt_w, rt_e = _pack_f(fe_t)
    ra_w, ra_e = _pack_f(fe_a)
    rp_w, rp_e = _pack_f(fe_p)
    xa_w, xa_e = _pack_f(fe_x)
    f_eps = rt_e + ra_e + rp_e + xa_e
    hfw = [
        torch.randn((64, 64), device="cuda") * 0.1, torch.zeros((64,), device="cuda"),
        torch.ones((64,), device="cuda"), torch.zeros((64,), device="cuda"),
        torch.randn((V, 64), device="cuda") * 0.1, torch.zeros((V,), device="cuda"),
        torch.randn((128, 128), device="cuda") * 0.1, torch.zeros((128,), device="cuda"),
        torch.ones((128,), device="cuda"), torch.zeros((128,), device="cuda"),
        torch.randn((64, 128), device="cuda") * 0.1, torch.zeros((64,), device="cuda"),
        torch.ones((64,), device="cuda"), torch.zeros((64,), device="cuda"),
        torch.randn((64, 64), device="cuda") * 0.1, torch.zeros((64,), device="cuda"),
    ]

    def _run_rollout(cat_in, rt_in, xa_in):
        pa = pos_a.clone()
        ha = head_a.clone()
        hva = hvec_a.clone()
        kvt = [k.clone() for k in kv_t]
        ptraj = torch.empty((N_r, num_rec * shift, 2), device="cuda")
        phead = torch.empty((N_r, num_rec * shift), device="cuda")
        ntok = torch.empty((N_r, num_rec), dtype=torch.int64, device="cuda")
        torch.ops.pufferlib.smart_decoder_rollout_cuda(
            hq0, kvt, pt2a_kv, traj_buf, all_tok_embs, ag_types, cat_in, mask_r,
            pa, ha, hva, pos_pl_r, orient_pl_r, ptr_ar, ptr_pr, ptraj, phead, ntok,
            all_w, rt_in, ra_w, rp_w, xa_in, f_eps, hfw, [1e-5, 1e-5, 1e-5],
            H_tok, num_rec, shift, 3, n_lay, 4, 8, 8 ** -0.5, 25.0, 16, 25.0, 16,
        )
        return ptraj, ntok

    pt_ref, nt_ref = _run_rollout(cat_sum, rt_w, xa_w)
    rt_mis = [_misalign(t) if i in (2, 3, 6, 10) else t for i, t in enumerate(rt_w)]
    xa_mis = [_misalign(t) if i in (1, 2, 5, 9) else t for i, t in enumerate(xa_w)]
    pt_mis, nt_mis = _run_rollout(_misalign(cat_sum), rt_mis, xa_mis)
    assert torch.equal(nt_mis, nt_ref)
    assert torch.equal(pt_mis, pt_ref)
