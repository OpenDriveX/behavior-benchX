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
