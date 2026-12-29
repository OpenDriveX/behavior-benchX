# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Regression tests for all implicit-invariant counterexample fixes (CPU & native C/C++).

Each test reproduces a specific formal counterexample found in the implicit-invariant audit
and verifies the repaired implementation handles boundary values, non-finite inputs,
extreme coordinate scales, OOB/malformed inputs, and exact parity cleanly.
"""

from __future__ import annotations

import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

import pufferlib._C  # noqa: F401


# ---------------------------------------------------------------------------
# Wave 1: C++ PufferLib / KD-Tree / BVH / WOSAC / SMART CPU Kernels
# ---------------------------------------------------------------------------


def test_compute_puff_advantage_cpu_nan_propagation_noncontig_and_guards():
    """compute_puff_advantage propagates NaN in ratio, writes back non-contiguous outputs, and validates rank/horizon."""
    vals = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32)
    rews = torch.tensor([[0.5, 0.5, 0.5]], dtype=torch.float32)
    terms = torch.zeros((1, 4), dtype=torch.float32)
    truncs = torch.zeros((1, 3), dtype=torch.float32)
    ratio = torch.tensor([[float("nan"), 1.0, 1.0]], dtype=torch.float32)

    buf = torch.full((1, 6), -99.0, dtype=torch.float32)
    adv_view = buf[:, ::2]
    assert not adv_view.is_contiguous()
    torch.ops.pufferlib.compute_puff_advantage(vals, rews, terms, truncs, ratio, adv_view, 0.99, 0.95, 1.0, 1.0)
    assert math.isnan(float(adv_view[0, 0].item()))
    assert torch.isfinite(adv_view[0, 1]) and torch.isfinite(adv_view[0, 2])
    assert torch.all(buf[:, 1::2] == -99.0)

    e0 = torch.empty((0, 0), dtype=torch.float32)
    e0_t = torch.empty((0, 1), dtype=torch.float32)
    torch.ops.pufferlib.compute_puff_advantage(e0, e0, e0_t, e0, e0, e0.clone(), 0.99, 0.95, 1.0, 1.0)

    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.compute_puff_advantage(
            vals.view(-1), rews.view(-1), terms.view(-1), truncs.view(-1), ratio.view(-1), adv_view.contiguous().view(-1), 0.99, 0.95, 1.0, 1.0
        )
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.compute_puff_advantage(
            vals, rews, torch.zeros((1, 2)), truncs, ratio, torch.zeros((1, 3)), 0.99, 0.95, 1.0, 1.0
        )


def test_interpolate_polylines_micro_tail_and_zero_length_segment():
    """interpolate_polylines_batch snaps degenerate micro-tails and matches map_tokenizer.py."""
    from pufferlib.prediction.map_tokenizer import interpolate_polyline

    pts = np.array([[0.0, 0.0], [5.0 + 1e-10, 0.0]], dtype=np.float64)
    py_out = interpolate_polyline(pts, distance=0.5, split_distance=5.0)
    assert py_out is not None
    assert py_out.shape == (1, 3, 3)

    px = torch.tensor([0.0, 5.0 + 1e-6], dtype=torch.float32)
    py = torch.tensor([0.0, 0.0], dtype=torch.float32)
    off = torch.tensor([0, 2], dtype=torch.int64)
    chunks, chunk_counts = torch.ops.pufferlib.interpolate_polylines_batch(px, py, off, 0.5, 5.0)
    assert chunks.shape == (1, 3, 3)
    assert int(chunk_counts[0].item()) == 1
    assert np.allclose(chunks.numpy(), py_out, atol=1e-4)

    with pytest.raises(ValueError):
        interpolate_polyline(pts, distance=5.0, split_distance=5.0)


def test_map_and_motion_kdtree_nonfinite_and_norm_mismatch_safe():
    """MapKdTree and MotionKdTree handle NaN coordinates and mismatched norms matching exact argmin without UB."""
    # 1) Codebook with NaN entry: must not trigger UB in nth_element and must match exact np.argmin
    cb_nan = torch.tensor(
        [
            [0.0, 0.0, 1.0, 0.0, 2.0, 0.0],
            [float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0],
            [10.0, 0.0, 11.0, 0.0, 12.0, 0.0],
        ],
        dtype=torch.float64,
    )
    sq_nan = torch.tensor([5.0, 0.0, 365.0], dtype=torch.float64)
    pts = torch.tensor([[[0.0, 0.0], [1.1, 0.0], [2.1, 0.0]]], dtype=torch.float32)
    cos_v = torch.tensor([1.0], dtype=torch.float32)
    sin_v = torch.tensor([0.0], dtype=torch.float32)
    h_nan = torch.ops.pufferlib.prepare_map_codebook_cpu(cb_nan, sq_nan)
    idx_nan = torch.ops.pufferlib.match_map_tokens_local_cpu(pts, cos_v, sin_v, cb_nan, sq_nan, h_nan)
    assert int(idx_nan[0].item()) == 1  # matches exact argmin (first NaN index)

    # 2) Finite codebook with deliberately mismatched sample_sq: KD-tree detects mismatch and runs exact scan
    cb_fin = torch.tensor(
        [
            [0.0, 0.0, 1.0, 0.0, 2.0, 0.0],
            [0.0, 0.0, 50.0, 0.0, 60.0, 0.0],
            [0.0, 0.0, 10.0, 0.0, 12.0, 0.0],
        ],
        dtype=torch.float64,
    )
    # Give entry 1 an artificially tiny sample_sq so exact score = sq - 2*dot is minimized at entry 1
    bad_sq = torch.tensor([1000.0, -5000.0, 1000.0], dtype=torch.float64)
    h_fin = torch.ops.pufferlib.prepare_map_codebook_cpu(cb_fin, bad_sq)
    idx_fin = torch.ops.pufferlib.match_map_tokens_local_cpu(pts, cos_v, sin_v, cb_fin, bad_sq, h_fin)
    assert int(idx_fin[0].item()) == 1

    # 3) Motion codebook with NaN entry builds cleanly without UB
    mcb = torch.zeros((40, 4, 2), dtype=torch.float64)
    for k in range(40):
        mcb[k, :, 0] = float(k)
    mcb[5, 0, 0] = float("nan")
    mcb_sum = mcb.sum(dim=1)
    mh = torch.ops.pufferlib.prepare_motion_codebook_cpu(mcb, mcb_sum)
    assert mh >= 0


def test_clean_agent_trajectories_multi_turn_heading_wrap():
    """clean_agent_trajectories_cpu matches upstream dataset.py and prepare_scenarios_stage1_cpu exactly."""
    pos = torch.zeros((2, 4, 2), dtype=torch.float32)
    head = torch.tensor(
        [
            [0.0, 2.0 * math.pi, 4.0 * math.pi, 6.0 * math.pi],
            [0.0, 3.0 * math.pi, 0.5, 2.5],
        ],
        dtype=torch.float32,
    )
    vel = torch.zeros((2, 4, 2), dtype=torch.float32)
    valid = torch.ones((2, 4), dtype=torch.bool)
    center = torch.zeros((2,), dtype=torch.float32)
    torch.ops.pufferlib.clean_agent_trajectories_cpu(pos, head, vel, valid, center)
    # Upstream PufferAI/behavior-bench computes hdiff = min(abs(dh), 2*pi - abs(dh)) without fmod,
    # keeping multi-turn unwrapped headings (>2*pi) identical to prepare_scenarios_stage1_cpu
    # while still clamping genuine in-range >1.0 rad jumps (e.g. 0.5 -> 2.5).
    assert math.isclose(float(head[0, 1].item()), 2.0 * math.pi, rel_tol=1e-5)
    assert math.isclose(float(head[1, 1].item()), 3.0 * math.pi, rel_tol=1e-5)
    assert math.isclose(float(head[1, 3].item()), 0.5, abs_tol=1e-5)


def test_fourier_embed_eval_cpu_inference_mode():
    """fourier_embed_eval_cpu must not crash inside torch.inference_mode() when OpenMP tiles run."""
    from pufferlib.prediction.smart.fourier_embedding import FourierEmbedding

    emb = FourierEmbedding(input_dim=3, hidden_dim=32, num_freq_bands=8).eval()
    x = torch.randn(2500, 3, dtype=torch.float32)
    with torch.no_grad():
        ref = emb(x)
    with torch.inference_mode():
        out = emb(x)
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)


def test_wosac_segbvh_nan_and_subnormal_dot_and_long_segment():
    """WOSAC road-edge BVH handles NaN polylines and long segments with subnormal dot products."""
    px = torch.tensor([0.0, 1e6, 0.0, 1e6], dtype=torch.float32)
    py = torch.tensor([0.0, 0.0, 10.0, 10.0], dtype=torch.float32)
    pl = torch.tensor([2, 2], dtype=torch.int64)
    bvh = torch.ops.pufferlib.prepare_road_edge_bvh_from_polylines_cpu(px, py, pl, 1e-3)
    qx = torch.tensor([[5e5]], dtype=torch.float32)
    qy = torch.tensor([[1.0]], dtype=torch.float32)
    ql = torch.tensor([[0.0]], dtype=torch.float32)
    qw = torch.tensor([[0.0]], dtype=torch.float32)
    qh = torch.tensor([[0.0]], dtype=torch.float32)
    qv = torch.tensor([[True]], dtype=torch.bool)
    d = torch.ops.pufferlib.wosac_distance_to_road_edge_bvh_cpu(qx, qy, ql, qw, qh, qv, px, py, pl, 1e-3, bvh)
    assert math.isclose(abs(float(d.item())), 1.0, abs_tol=1e-3)

    # NaN in road polyline must not trigger UB during BVH nth_element construction
    px_nan = torch.tensor([0.0, float("nan"), 0.0, 10.0], dtype=torch.float32)
    py_nan = torch.tensor([0.0, 0.0, 5.0, 5.0], dtype=torch.float32)
    bvh_nan = torch.ops.pufferlib.prepare_road_edge_bvh_from_polylines_cpu(px_nan, py_nan, pl, 1e-3)
    d2 = torch.ops.pufferlib.wosac_distance_to_road_edge_bvh_cpu(
        torch.tensor([[5.0]], dtype=torch.float32),
        torch.tensor([[6.0]], dtype=torch.float32),
        ql, qw, qh, qv, px_nan, py_nan, pl, 1e-3, bvh_nan,
    )
    assert math.isclose(abs(float(d2.item())), 1.0, abs_tol=1e-3)


def test_wosac_utm_scale_minkowski_and_spatial_grid_no_false_negative():
    """UTM coordinates (x0=4e6, y0=4e6), +/-pi/2 tie, and nv=140 grid never flip collision sign."""
    from pufferlib.ocean.benchmark import geometry_utils as gu
    from pufferlib.ocean.benchmark import interaction_features as ifeat

    # 1) UTM y0=4e6 Minkowski octagon convexity counterexample
    x0, y0 = 4.0e6, 4.0e6
    a_c = gu.get_2d_box_corners(torch.tensor([[x0, y0, 4.5, 2.0, 0.3]], dtype=torch.float64))
    b_c = gu.get_2d_box_corners(torch.tensor([[x0 + 2.0, y0 + 0.5, 4.5, 2.0, 0.3 + math.pi / 2.0]], dtype=torch.float64))
    ref_a = gu.get_2d_box_corners(torch.tensor([[0.0, 0.0, 4.5, 2.0, 0.3]], dtype=torch.float64))
    ref_b = gu.get_2d_box_corners(torch.tensor([[2.0, 0.5, 4.5, 2.0, 0.3 + math.pi / 2.0]], dtype=torch.float64))
    sd_utm = float(
        gu.signed_distance_from_point_to_convex_polygon(
            torch.zeros((1, 2), dtype=torch.float64),
            gu.minkowski_sum_of_box_and_box_points(a_c, -b_c),
        ).item()
    )
    sd_ref = float(
        gu.signed_distance_from_point_to_convex_polygon(
            torch.zeros((1, 2), dtype=torch.float64),
            gu.minkowski_sum_of_box_and_box_points(ref_a, -ref_b),
        ).item()
    )
    assert sd_utm < 0.0 and sd_ref < 0.0
    assert math.isclose(sd_utm, sd_ref, abs_tol=1e-5)

    # 2) nv=140 at x0=4e6 triggers WosacSpatialGrid: overlapping pair (-0.15m) must NOT be missed
    N = 140
    xs = torch.full((N, 1, 1), x0, dtype=torch.float32)
    ys = torch.arange(N, dtype=torch.float32).reshape(N, 1, 1) * 10.0 + y0
    xs[1, 0, 0] = x0 + 4.35
    ys[1, 0, 0] = y0
    ls = torch.full((N, 1, 1), 4.5, dtype=torch.float32)
    ws = torch.full((N, 1, 1), 2.0, dtype=torch.float32)
    hs = torch.zeros((N, 1, 1), dtype=torch.float32)
    val = torch.ones((N, 1, 1), dtype=torch.bool)
    eval_mask = torch.zeros(N, dtype=torch.bool)
    eval_mask[0] = True
    dists = ifeat.compute_distance_to_nearest_object(xs, ys, ls, ws, hs, val, eval_mask)
    assert float(dists[0, 0, 0].item()) < -0.10, f"Collision missed at UTM scale nv=140: got {dists[0, 0, 0]}"

    # 3) Degenerate L=0, W=0 box does not produce NaN or divide-by-zero
    ls0 = torch.zeros((2, 1, 1), dtype=torch.float32)
    ws0 = torch.zeros((2, 1, 1), dtype=torch.float32)
    xs0 = torch.tensor([[[0.0]], [[3.0]]], dtype=torch.float32)
    ys0 = torch.tensor([[[0.0]], [[4.0]]], dtype=torch.float32)
    d0 = ifeat.compute_distance_to_nearest_object(
        xs0, ys0, ls0, ws0, torch.zeros((2, 1, 1)), torch.ones((2, 1, 1), dtype=torch.bool), torch.tensor([True, True])
    )
    assert math.isclose(float(d0[0, 0, 0].item()), 5.0, abs_tol=1e-4)


def test_wosac_check_identical_rollouts_stride0_nan_and_histogram_zero_smoothing():
    """Stride-0 NaN view is not treated as identical, and histogram_estimate with additive_smoothing=0 all-NaN returns NaN."""
    from pufferlib.ocean.benchmark import estimators

    base = torch.tensor([float("nan")], dtype=torch.float32)
    view = base.expand(3, 4, 5)
    assert not bool(torch.ops.pufferlib.wosac_check_identical_rollouts_cpu(view, view, view, 1))

    # additive_smoothing=0 with all-NaN simulated values -> NaN (not -inf or 0)
    log_vals_1d = np.array([1.0], dtype=np.float64)
    sim_vals_2d = np.full((1, 4), np.nan, dtype=np.float64)
    ll = estimators.histogram_estimate(log_vals_1d, sim_vals_2d, min_val=0.0, max_val=5.0, num_bins=5, additive_smoothing=0.0)
    assert np.isnan(ll).all()

    log_vals_ts = np.array([[[1.0, 2.0]]], dtype=np.float64)
    sim_vals_ts = np.full((1, 4, 2), np.nan, dtype=np.float64)
    c_ll = torch.ops.pufferlib.wosac_histogram_ll_timeseries_cpu(
        torch.from_numpy(log_vals_ts), torch.from_numpy(sim_vals_ts), 0.0, 5.0, 5, 0.0, False
    )
    assert torch.isnan(c_ll).all()


def test_wosac_displacement_error_3d_includes_z_and_ttc_short_T():
    """compute_displacement_error_3d uses z-axis; compute_time_to_collision works for T<=2."""
    from pufferlib.ocean.benchmark import interaction_features as ifeat
    from pufferlib.ocean.benchmark.metrics import compute_displacement_error_3d

    x = np.zeros((1, 1, 3), dtype=np.float64)
    y = np.zeros((1, 1, 3), dtype=np.float64)
    z = np.zeros((1, 1, 3), dtype=np.float64)
    z_ref = np.full((1, 1, 3), 4.0, dtype=np.float64)
    err = compute_displacement_error_3d(x, y, z, x, y, z_ref)
    assert np.allclose(err, 4.0, atol=1e-6)

    for T in (1, 2):
        cx = torch.zeros((2, 1, T), dtype=torch.float32)
        cx[1, 0, :] = 10.0
        ttc = ifeat.compute_time_to_collision(
            cx,
            torch.zeros((2, 1, T), dtype=torch.float32),
            torch.full((2, 1, T), 4.5, dtype=torch.float32),
            torch.full((2, 1, T), 2.0, dtype=torch.float32),
            torch.zeros((2, 1, T), dtype=torch.float32),
            torch.ones((2, 1, T), dtype=torch.bool),
            torch.tensor([True, True]),
            seconds_per_step=0.1,
        )
        assert ttc.shape == (2, 1, T)


def test_radius_2d_cpu_counterexample_negative_r_and_unlimited_neighbors():
    """radius_2d_cpu fixes 3x3 grid miss at px=22468, qx=28085; negative r -> empty; max_num_neighbors<=0 -> unlimited."""
    r = float(np.nextafter(np.float32(5617.0), np.float32(np.inf)))
    N = 200
    x = torch.full((N, 2), -1e5, dtype=torch.float32)
    y = torch.full((N, 2), -1e5, dtype=torch.float32)
    x[0] = torch.tensor([22468.0, 0.0])
    y[0] = torch.tensor([28085.0, 0.0])
    ptr = torch.tensor([0, N], dtype=torch.int64)
    edge = torch.ops.pufferlib.radius_2d_cpu(x, y, ptr, ptr, r, 0, False, False)
    pairs = set(zip(edge[0].tolist(), edge[1].tolist()))
    assert (0, 0) in pairs, "Spatial hash missed exact boundary neighbor at px=22468, qx=28085!"

    ptr4 = torch.tensor([0, 4], dtype=torch.int64)
    e_neg = torch.ops.pufferlib.radius_2d_cpu(x[:4], y[:4], ptr4, ptr4, -1.0, 10, False, False)
    assert e_neg.shape == (2, 0)

    p = torch.zeros((10, 2), dtype=torch.float32)
    ptr10 = torch.tensor([0, 10], dtype=torch.int64)
    e_unlim = torch.ops.pufferlib.radius_2d_cpu(p, p, ptr10, ptr10, 1.0, 0, False, False)
    assert e_unlim.shape[1] == 100


def test_fourier_embed_and_smart_edge_attn_cpu_nan_and_bounds():
    """fourier_embed_eval_cpu preserves NaN across ReLU; smart_edge_attn_cpu propagates NaN and rejects OOB edges."""
    from pufferlib.prediction.smart.fourier_embedding import FourierEmbedding

    fe = FourierEmbedding(input_dim=2, hidden_dim=16, num_freq_bands=8).eval()
    freq_2pi, w0, b0, ln_w, ln_b, ln_eps, w1, b1_sum = fe._pack_eval_weights_fresh()
    c = torch.tensor([[0.5, 0.2], [float("nan"), 0.1]], dtype=torch.float32)
    out = torch.ops.pufferlib.fourier_embed_eval_cpu(
        c, freq_2pi, w0, b0.squeeze(1).contiguous(), ln_w.squeeze(1).contiguous(), ln_b.squeeze(1).contiguous(),
        float(ln_eps), w1, b1_sum, fe.to_out[0].weight, fe.to_out[0].bias, float(fe.to_out[0].eps),
        fe.to_out[2].weight, fe.to_out[2].bias,
    )
    assert torch.isfinite(out[0]).all()
    assert torch.isnan(out[1]).all()

    q = torch.zeros((4, 2, 8), dtype=torch.float32)
    k = torch.zeros((4, 2, 8), dtype=torch.float32)
    v = torch.ones((4, 2, 8), dtype=torch.float32)
    bad_ei = torch.tensor([[0, 99], [0, 1]], dtype=torch.int64)
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.smart_edge_attn_cpu(q, k, v, None, None, None, 1e-5, None, None, bad_ei, 2, 8, 1.0)

    q_nan = q.clone()
    q_nan[1, 0, 0] = float("nan")
    good_ei = torch.tensor([[0, 1], [0, 1]], dtype=torch.int64)
    a_out = torch.ops.pufferlib.smart_edge_attn_cpu(q_nan, k, v, None, None, None, 1e-5, None, None, good_ei, 2, 8, 1.0)
    assert torch.isfinite(a_out[0]).all()
    assert torch.isnan(a_out[1, :8]).all()


# ---------------------------------------------------------------------------
# Wave 3: Drive C Engine & Bindings
# ---------------------------------------------------------------------------


def test_drive_c_engine_gt128_agents_large_bus_snapshot_and_double_close(tmp_path: Path, monkeypatch):
    """Drive C engine handles >128 agents, 20m bus collisions, empty map_ids, snapshot metadata, and DriveBatch double-close."""
    from pufferlib.ocean.drive import binding
    from pufferlib.ocean.drive.batch_env import DriveBatch
    from pufferlib.ocean.drive.drive import Drive, save_map_binary

    # Map with two 26m buses at k=0 (x=0, vx=5) and k=1 (x=18.4, vx=0): after Drive's 0.7x box scaling
    # each has length 18.2m (no overlap at t=0: gap 0.2m), then on step 1 dx=0.5m -> center dist=17.9m
    # (d^2 = 320.4 > old hardcoded 225.0f cap!) while half-length sum = 18.2m > 17.9m (colliding!).
    objs = []
    for k in range(20):
        if k == 0:
            x, y, length, width, vx = 0.0, 0.0, 26.0, 3.0, 5.0
        elif k == 1:
            x, y, length, width, vx = 18.4, 0.0, 26.0, 3.0, 0.0
        else:
            x, y, length, width, vx = 60.0 + (k % 10) * 10.0, 60.0 + (k // 10) * 10.0, 4.5, 2.0, 1.0
        objs.append(
            {
                "id": k + 1,
                "type": "vehicle",
                "position": [{"x": x + vx * 0.1 * t, "y": y, "z": 0.0} for t in range(10)],
                "velocity": [{"x": vx, "y": 0.0, "z": 0.0} for _ in range(10)],
                "heading": [0.0 for _ in range(10)],
                "valid": [1 for _ in range(10)],
                "width": width,
                "length": length,
                "height": 2.0,
                "goalPosition": {"x": x + 10.0, "y": y, "z": 1.5},
                "mark_as_expert": 0,
            }
        )
    roads = [
        {
            "id": 100,
            "type": "road_edge",
            "geometry": [{"x": -50.0, "y": -20.0, "z": 0.0}, {"x": 300.0, "y": -20.0, "z": 0.0}],
            "map_element_id": 15,
        }
    ]
    split_dir = tmp_path / "training"
    split_dir.mkdir()
    save_map_binary(
        {"objects": objs, "roads": roads, "sdc_track_index": 0, "tracks_to_predict": []},
        str(split_dir / "map_000000.bin"),
        unique_map_id=0,
        trajectory_length=10,
    )
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(tmp_path))

    # Empty map_ids=[] returns 0 environments cleanly (instead of silently falling back to map 0)
    offsets_empty, mids_empty, n_envs_empty = binding.shared(
        data_root=str(tmp_path),
        split="training",
        map_id=0,
        num_maps=1,
        num_agents=140,
        init_mode=0,
        control_mode=0,
        init_steps=0,
        max_controlled_agents=-1,
        goal_behavior=0,
        goal_target_distance=10.0,
        goal_lane_change_prob=0.0,
        goal_speed=0.0,
        use_all_maps=False,
        map_ids=[],
    )
    assert n_envs_empty == 0 and list(mids_empty) == [] and list(offsets_empty) == [0]

    env = Drive(
        num_agents=20,
        num_maps=1,
        resample_frequency=0,
        episode_length=5,
        use_all_maps=True,
        action_type="continuous",
        collision_behavior="ignore",
    )
    batch = None
    snap = None
    try:
        env.reset(seed=0)
        batch = DriveBatch.from_env(env, num_envs=1)
        actions = np.zeros((batch.agents_per_env, batch.actions.shape[1]), dtype=batch.actions.dtype)
        batch.step(actions)

        coll_state, coll_with, coll_x, coll_y, other_x, other_y = binding.vec_get_ego_collision_info(batch.c_envs, 0)
        assert coll_state == 1, f"Expected 26m bus vehicle collision at d=16m (>15m cap), got state={coll_state}"
        assert coll_with == 1, f"Expected collision with agent 1, got {coll_with}"

        # Snapshot save/restore preserves all collision metadata (collided_with_index, collision_x/y, other_x/y)
        snap = binding.vec_create_snapshot(batch.c_envs)
        batch.step(actions)
        binding.vec_restore_snapshot(batch.c_envs, snap)
        restored_info = binding.vec_get_ego_collision_info(batch.c_envs, 0)
        assert restored_info == (coll_state, coll_with, coll_x, coll_y, other_x, other_y)

        # vec_render OOB env_idx raises cleanly
        with pytest.raises((ValueError, IndexError)):
            binding.vec_render(batch.c_envs, 999)

        # Protobuf repeated field 3 merge in parse_scenario_connectivity_bytes:
        # MapFeature { id=10, lane(field 3) { entry_lanes=[1] }, lane(field 3) { exit_lanes=[2] } }
        def _varint(v: int) -> bytes:
            out = bytearray()
            while True:
                b = v & 0x7F
                v >>= 7
                if v:
                    out.append(b | 0x80)
                else:
                    out.append(b)
                    return bytes(out)

        def _ld(field_num: int, payload: bytes) -> bytes:
            return _varint((field_num << 3) | 2) + _varint(len(payload)) + payload

        lane_part1 = _varint((9 << 3) | 0) + _varint(1)   # entry_lanes = [1]
        lane_part2 = _varint((10 << 3) | 0) + _varint(2)  # exit_lanes = [2]
        mf = _varint((1 << 3) | 0) + _varint(10) + _ld(3, lane_part1) + _ld(3, lane_part2)
        scen = _ld(8, mf)  # Scenario.map_features = field 8
        _sid, conn = binding.parse_scenario_connectivity_bytes(scen)
        assert 10 in conn
        assert conn[10]["entry_lanes"] == [1] and conn[10]["exit_lanes"] == [2]
    finally:
        if snap is not None:
            binding.vec_free_snapshot(snap)
        if batch is not None:
            batch.close()
            # Double-close must be a safe no-op (no double-free!)
            batch.close()
        env.close()


# ---------------------------------------------------------------------------
# Wave 4: Python Modules (Prediction, Checkpoints, Eval, Planning, nuPlan, Infra)
# ---------------------------------------------------------------------------


def test_binary_reader_rejects_oom_bomb(tmp_path: Path):
    """binary_reader rejects absurdly large header counts instead of OOM-allocating."""
    from pufferlib.prediction.binary_reader import read_binary_scenario

    bad_bin = tmp_path / "bomb.bin"
    bad_bin.write_bytes(struct.pack("<ii", 0, 1_000_000_000))
    with pytest.raises(ValueError):
        read_binary_scenario(str(bad_bin))


def test_wrap_angle_and_graph_data_fixes():
    """wrap_angle maps +pi -> -pi; dense_to_sparse handles rectangular; coalesce uses num_nodes; Batch checks shapes & _slice_dict."""
    from pufferlib.prediction.smart.graph_data import Batch, HeteroData, coalesce, dense_to_sparse
    from pufferlib.prediction.smart.utils import wrap_angle

    w = wrap_angle(torch.tensor([math.pi, -math.pi, 3.0 * math.pi], dtype=torch.float64))
    assert torch.all(w >= -math.pi) and torch.all(w < math.pi)

    adj = torch.tensor([[0.0, 1.0, 0.0, 0.0, 2.0], [3.0, 0.0, 0.0, 4.0, 0.0]])
    ei, ew = dense_to_sparse(adj)
    assert ei.shape == (2, 4)
    assert ei[0].tolist() == [0, 0, 1, 1]
    assert ei[1].tolist() == [1, 4, 0, 3]
    assert ew.tolist() == [1.0, 2.0, 3.0, 4.0]

    ei2 = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    c_ei, _ = coalesce(ei2, None, num_nodes=5)
    assert c_ei.shape == (2, 2)

    d1 = HeteroData()
    d1["a"]["x"] = torch.zeros((2, 3))
    d2 = HeteroData()
    d2["a"]["x"] = torch.zeros((2, 4))
    with pytest.raises((ValueError, RuntimeError)):
        Batch.from_data_list([d1, d2])

    d3 = HeteroData()
    d3["a"]["x"] = torch.ones((3, 3))
    b = Batch.from_data_list([d1, d3])
    b2 = b.to("cpu")
    assert hasattr(b2, "_slice_dict") and b2._slice_dict["a"]["x"].tolist() == [0, 2, 5]


def test_checkpoints_dedup_neg_conj_and_prefix_collision():
    """dedup_shared_state_dict does not corrupt neg/conj views and avoids prefix-collision key corruption."""
    from pufferlib.checkpoints import dedup_shared_state_dict

    base = torch.tensor([1.0, 2.0, 3.0])
    neg_v = torch._neg_view(base)
    cbase = torch.tensor([1.0 + 2.0j, 3.0 - 4.0j])
    conj_v = torch.conj(cbase)
    sd = {"a": base, "b_neg": neg_v, "c": cbase, "d_conj": conj_v}
    clean, aliases, _ = dedup_shared_state_dict(sd)
    assert "b_neg" not in aliases and "d_conj" not in aliases
    assert torch.equal(clean["b_neg"], torch.tensor([-1.0, -2.0, -3.0]))
    assert torch.equal(clean["d_conj"], torch.tensor([1.0 - 2.0j, 3.0 + 4.0j]))


def test_collision_classifier_numpy_and_single_point_and_overlap():
    """collision_classifier handles numpy arrays, single-point straddling, and negative collided_with_index fallback."""
    from pufferlib.evaluation import collision_classifier as cc

    tx = np.array([0.0, 10.0], dtype=np.float64)
    ty = np.array([0.0, 0.0], dtype=np.float64)
    assert math.isclose(cc.min_point_to_polyline_dist(5.0, 2.0, tx, ty), 2.0, abs_tol=1e-6)

    lanes = [([0.0], [0.0]), ([0.1], [0.0])]
    assert cc._position_in_multiple_lanes(0.05, 0.0, width=2.0, lanes=lanes, lane_half_width=1.5)

    ego = {"x": 0.0, "y": 0.0, "heading": 0.0, "length": 4.5, "width": 2.0, "vx": 5.0, "vy": 0.0, "collided_with_index": -1}
    other = {"x": 3.0, "y": 0.0, "heading": 0.0, "length": 4.5, "width": 2.0, "vx": 0.0, "vy": 0.0}
    found = cc.find_colliding_entity(ego, [ego, other], active_indices=[0, 1], static_indices=[])
    assert found is other


def test_evaluation_metrics_negative_return_and_uncertainty_normal_and_const():
    """MetricsWriter handles negative returns/scores; uncertainty handles Normal epistemic & constant arrays."""
    from pufferlib.evaluation.metrics import MapMetrics, MetricsWriter
    from pufferlib.evaluation.uncertainty import compute_epistemic, plot_uncertainty_correlation

    m1 = MapMetrics(map_id=0, total_reward=-5.0, episode_return=-5.0, score=-2.0, num_steps=10, goal_reached=False, collision_rate=0.0, offroad_rate=0.0)
    m2 = MapMetrics(map_id=1, total_reward=-3.0, episode_return=-3.0, score=-1.0, num_steps=10, goal_reached=True, collision_rate=0.0, offroad_rate=0.0)
    with tempfile.TemporaryDirectory() as td:
        mw = MetricsWriter(td)
        summary = mw.compute_summary_dict([m1, m2])
        assert math.isclose(summary["episode_return"]["mean"], -4.0, abs_tol=1e-6)
        assert math.isclose(summary["score"]["mean"], -1.5, abs_tol=1e-6)

        dists = [
            torch.distributions.Normal(torch.tensor([[0.0, 1.0]]), torch.tensor([[1.0, 1.0]])),
            torch.distributions.Normal(torch.tensor([[2.0, 1.0]]), torch.tensor([[1.0, 1.0]])),
        ]
        ep = compute_epistemic(dists)
        assert math.isfinite(ep) and ep > 0.0

        plot_uncertainty_correlation([1.0] * 10, [1.0] * 10, [1.0] * 10, td)


def test_planning_policy_and_smart_history_buffer_fixes():
    """Verify policy jerk LUT defaults and SMART HistoryBuffer dt/sliding window."""
    from pufferlib.planning.policy import PPOConfig, WorldModelConfig
    from pufferlib.planning.smart import HistoryBuffer

    ppo_cfg = PPOConfig(policy_action_type="jerk")
    wm_cfg = WorldModelConfig(policy_action_type="jerk")
    assert len(ppo_cfg.accel_values) > 0 and len(wm_cfg.accel_values) > 0

    hb = HistoryBuffer(max_agents=3, max_steps=5, dt=0.2)
    for step in range(7):
        hb.append(
            x=np.full(3, float(step), dtype=np.float32),
            y=np.zeros(3, dtype=np.float32),
            heading=np.zeros(3, dtype=np.float32),
            width=np.full(3, 2.0, dtype=np.float32),
            length=np.full(3, 4.5, dtype=np.float32),
            num_agents=3,
        )
    assert hb.num_steps == 5
    # With dt=0.2 and dx=1.0 per step, estimated vx should be 1.0 / 0.2 = 5.0 m/s
    assert math.isclose(float(hb.velocity[0, 4, 0]), 5.0, abs_tol=1e-4)


def test_nuplan_bicycle_dynamics_reverse_braking_and_stop_at_zero():
    """Bicycle dynamics stop_at_zero=True prevents reverse creep and handles signed reverse braking."""
    from pufferlib.nuplan_integration.bicycle_dynamics import step as bike_step

    x, y, h, vx, vy = bike_step(0.0, 0.0, 0.0, 0.2, 0.0, acceleration=-10.0, steering=0.0, vehicle_length=4.5, dt=0.1, stop_at_zero=True)
    assert vx == 0.0 and vy == 0.0

    _, _, _, vx2, _ = bike_step(0.0, 0.0, 0.0, -2.0, 0.0, acceleration=5.0, steering=0.0, vehicle_length=4.5, dt=0.1, stop_at_zero=False)
    assert vx2 > -2.0 and math.isclose(vx2, -1.5, abs_tol=1e-5)


def test_hardware_uuid_and_comma_gpu_name_and_sweep_runner_flags():
    """hardware.py handles UUID CUDA_VISIBLE_DEVICES and comma in GPU names; sweep_runner rejects negative index."""
    from pufferlib.hardware import GpuInfo, _filter_visible_gpus, _parse_cuda_visible_devices

    gpus = [
        GpuInfo(index=0, physical_index=0, name="NVIDIA GeForce RTX 4090, Rev A", total_vram_bytes=24 * 1024**3, free_vram_bytes=23 * 1024**3, uuid="GPU-aaaa-1111"),
        GpuInfo(index=1, physical_index=1, name="NVIDIA GeForce RTX 4090", total_vram_bytes=24 * 1024**3, free_vram_bytes=23 * 1024**3, uuid="GPU-bbbb-2222"),
    ]
    allow_gpu, tokens = _parse_cuda_visible_devices("GPU-bbbb-2222")
    assert allow_gpu is True
    vis = _filter_visible_gpus(gpus, tokens)
    assert len(vis) == 1 and vis[0].physical_index == 1

    sweep_script = Path(__file__).resolve().parents[1] / "scripts" / "slurm" / "sweep_runner.py"
    p = subprocess.run(
        [sys.executable, str(sweep_script), "--trial-index", "-1"],
        capture_output=True,
        text=True,
    )
    assert p.returncode != 0


def test_policy_jerk_lut_asymmetric_decoding_exact():
    """PPOPlanner and WorldModelPlanner normalize JERK longitudinal actions asymmetrically matching drive.h."""
    from types import SimpleNamespace
    from pufferlib.planning.policy import PPOConfig, PPOPlanner, WorldModelConfig, WorldModelPlanner

    env_proxy = SimpleNamespace(
        dynamics_model="jerk",
        emit_jerk_ego_obs=0,
        include_global_state=0,
        max_partner_objects=32,
        max_road_objects=200,
    )
    lb = np.array([-1.0, -1.0], dtype=np.float32)
    ub = np.array([1.0, 1.0], dtype=np.float32)

    ppo = PPOPlanner(env_proxy, 0, lb, ub, PPOConfig(device="cpu", policy_action_type="discrete"))
    wm = WorldModelPlanner(env_proxy, 0, lb, ub, WorldModelConfig(device="cpu", policy_action_type="discrete"))

    expected_long = np.array([-15.0, -4.0, 0.0, 4.0], dtype=np.float32)
    expected_lat = np.array([-4.0, 0.0, 4.0], dtype=np.float32)
    for planner in (ppo, wm):
        accel_lut = planner._accel_lut.cpu().numpy()
        steer_lut = planner._steer_lut.cpu().numpy()
        # Simulate drive.h continuous JERK decoding: <0 -> * 15.0, >=0 -> * 4.0
        decoded_long = np.where(accel_lut < 0.0, accel_lut * 15.0, accel_lut * 4.0)
        decoded_lat = steer_lut * 4.0
        assert np.allclose(decoded_long, expected_long, atol=1e-6), f"Got {decoded_long}"
        assert np.allclose(decoded_lat, expected_lat, atol=1e-6), f"Got {decoded_lat}"


def test_smart_history_buffer_preserves_metadata_for_absent_agents():
    """HistoryBuffer.append preserves width/length/agent_type of agents absent in later frames."""
    from pufferlib.planning.smart import HistoryBuffer

    hb = HistoryBuffer(max_agents=2, max_steps=4, dt=0.1)
    hb.append(
        x=np.array([0.0, 5.0], dtype=np.float32),
        y=np.array([0.0, 1.0], dtype=np.float32),
        heading=np.array([0.0, 0.5], dtype=np.float32),
        width=np.array([2.0, 0.8], dtype=np.float32),
        length=np.array([4.5, 0.8], dtype=np.float32),
        num_agents=2,
        agent_type=np.array([0, 2], dtype=np.int64),
    )
    # Step 1: pedestrian slot 1 temporarily occluded (x=-10000 / zero placeholder metadata)
    hb.append(
        x=np.array([1.0, -10000.0], dtype=np.float32),
        y=np.array([0.0, -10000.0], dtype=np.float32),
        heading=np.array([0.0, 0.0], dtype=np.float32),
        width=np.array([2.0, 0.0], dtype=np.float32),
        length=np.array([4.5, 0.0], dtype=np.float32),
        num_agents=2,
        agent_type=np.array([0, 0], dtype=np.int64),
    )
    assert math.isclose(float(hb.width[1]), 0.8, abs_tol=1e-6)
    assert math.isclose(float(hb.length[1]), 0.8, abs_tol=1e-6)
    assert int(hb.agent_type[1]) == 2


def test_vec_wosac_commit_rollout_nonfinite_valid_parity():
    """C vec_wosac_commit_rollout marks NaN/Inf positions invalid identically to _detect_sim_valid."""
    from pufferlib.ocean.benchmark.eval_realism import _detect_sim_valid
    from pufferlib.ocean.drive import binding

    for sx_vals in (
        [[1.0], [float("nan")]],
        [[float("nan")], [1.0]],
        [[float("inf")], [1.0]],
        [[1.0], [float("-inf")]],
    ):
        sx = np.array(sx_vals, dtype=np.float32)
        sy = np.zeros_like(sx)
        sz = np.zeros_like(sx)
        sh = np.zeros_like(sx)
        ox = np.zeros((1, 1, 2), dtype=np.float32)
        oy = np.zeros((1, 1, 2), dtype=np.float32)
        oz = np.zeros((1, 1, 2), dtype=np.float32)
        oh = np.zeros((1, 1, 2), dtype=np.float32)
        ov = np.ones((1, 1, 2), dtype=bool)
        binding.vec_wosac_commit_rollout(sx, sy, sz, sh, 0, ox, oy, oz, oh, ov, 1)
        expected = _detect_sim_valid(ox)
        assert np.array_equal(ov, expected), f"Mismatch for {sx_vals}: C={ov} vs Py={expected}"


def test_pdm_ppo_uncertainty_none_lstm_normal_and_hybrid_thread_local():
    """PDMPPONuPlanPlanner handles _lstm_h=None and Normal distributions; hybrid_controller is thread-isolated."""
    pytest.importorskip("nuplan")
    import threading
    from types import SimpleNamespace
    from pufferlib.nuplan_integration import hybrid_controller
    from pufferlib.nuplan_integration.pdm_ppo_planner import PDMPPONuPlanPlanner

    class _DummyEnsemblePolicy:
        def __init__(self, mean_val: float, value_val: float):
            self._m = mean_val
            self._v = value_val

        def forward_eval(self, obs_tensor, state):
            dist = torch.distributions.Normal(
                torch.full((1, 2), self._m, dtype=torch.float32),
                torch.ones((1, 2), dtype=torch.float32),
            )
            return dist, torch.tensor([[self._v]], dtype=torch.float32)

    planner = PDMPPONuPlanPlanner.__new__(PDMPPONuPlanPlanner)
    planner._device = torch.device("cpu")
    planner._ppo_planner = SimpleNamespace(_obs_buf=np.zeros(8, dtype=np.float32), _lstm_h=None, _lstm_c=None)
    planner._ensemble_policies = [_DummyEnsemblePolicy(0.0, 1.0), _DummyEnsemblePolicy(2.0, 3.0)]
    planner._ensemble_lstm_h = [torch.zeros(1, 4), torch.zeros(1, 4)]
    planner._ensemble_lstm_c = [torch.zeros(1, 4), torch.zeros(1, 4)]

    epistemic, val_var = planner._compute_uncertainty(None)
    assert math.isfinite(epistemic) and math.isclose(epistemic, 2.0, abs_tol=1e-5)
    assert math.isclose(val_var, 1.0, abs_tol=1e-5)

    # Thread isolation for hybrid_controller.set_use_pdm / get_use_pdm
    results = {}
    barrier = threading.Barrier(2)

    def _worker(name: str, flag: bool):
        hybrid_controller.set_use_pdm(flag)
        barrier.wait()
        results[name] = hybrid_controller.get_use_pdm()

    t1 = threading.Thread(target=_worker, args=("t1", True))
    t2 = threading.Thread(target=_worker, args=("t2", False))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert results == {"t1": True, "t2": False}


def test_estimators_histogram_zero_smoothing_no_runtime_warning():
    """histogram_estimate and broadcast_det emit zero RuntimeWarnings on additive_smoothing=0 all-NaN."""
    import warnings
    from pufferlib.ocean.benchmark import estimators

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ll1 = estimators.histogram_estimate(
            np.array([1.0], dtype=np.float64),
            np.full((1, 4), np.nan, dtype=np.float64),
            min_val=0.0,
            max_val=5.0,
            num_bins=5,
            additive_smoothing=0.0,
        )
        sim_bcast = np.broadcast_to(np.full((1, 1, 3), np.nan, dtype=np.float64), (1, 4, 3))
        log_ts = np.ones((1, 1, 3), dtype=np.float64)
        ll2 = estimators.log_likelihood_estimate_timeseries(
            log_ts, sim_bcast, 0.0, 5.0, 5, 0.0, treat_timesteps_independently=True
        )
        ll3 = estimators.log_likelihood_estimate_timeseries(
            log_ts, sim_bcast, 0.0, 5.0, 5, 0.0, treat_timesteps_independently=False
        )
    runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warns == [], f"Unexpected RuntimeWarnings: {[str(w.message) for w in runtime_warns]}"
    assert np.isnan(ll1).all() and np.isnan(ll2).all() and np.isnan(ll3).all()


def test_drive_compute_obs_external_validation(tmp_path: Path):
    """compute_obs_external normalizes float64/non-contiguous arrays, filters NaN rows, and rejects bad shapes cleanly."""
    from pufferlib.ocean.drive import binding
    from pufferlib.ocean.drive.drive import save_map_binary

    objs = [
        {
            "id": 1,
            "type": "vehicle",
            "position": [{"x": 0.0, "y": 0.0, "z": 0.0} for _ in range(5)],
            "velocity": [{"x": 1.0, "y": 0.0, "z": 0.0} for _ in range(5)],
            "heading": [0.0 for _ in range(5)],
            "valid": [1 for _ in range(5)],
            "width": 2.0,
            "length": 4.5,
            "height": 1.5,
            "goalPosition": {"x": 20.0, "y": 0.0, "z": 0.0},
            "mark_as_expert": 0,
        }
    ]
    roads = [
        {
            "id": 100,
            "type": "road_edge",
            "geometry": [{"x": -10.0, "y": -5.0, "z": 0.0}, {"x": 50.0, "y": -5.0, "z": 0.0}],
            "map_element_id": 15,
        }
    ]
    map_file = tmp_path / "map_000000.bin"
    save_map_binary(
        {"objects": objs, "roads": roads, "sdc_track_index": 0, "tracks_to_predict": []},
        str(map_file),
        unique_map_id=0,
        trajectory_length=5,
    )
    obs_buf = np.zeros((1, 2750), dtype=np.float32)
    handle = binding.init_obs_env(str(map_file), obs_buf)
    try:
        # Float64 + non-contiguous + NaN agent row must succeed and ignore NaN partner
        raw_f64 = np.array(
            [
                [float("nan"), 0.0, 0.0, 0.0, 0.0, 2.0, 4.5, 1.0],
                [5.0, 0.0, 0.0, 1.0, 0.0, 2.0, 4.5, 1.0],
            ],
            dtype=np.float64,
        )
        noncontig = np.asfortranarray(raw_f64)
        binding.compute_obs_external(handle, 0.0, 0.0, 0.0, 1.0, 0.0, 2.0, 4.5, 20.0, 0.0, noncontig)
        assert np.all(np.isfinite(obs_buf))

        # 1D or <7 cols rejected cleanly with ValueError
        with pytest.raises(ValueError):
            binding.compute_obs_external(handle, 0.0, 0.0, 0.0, 1.0, 0.0, 2.0, 4.5, 20.0, 0.0, np.zeros((8,), dtype=np.float32))
        with pytest.raises(ValueError):
            binding.compute_obs_external(handle, 0.0, 0.0, 0.0, 1.0, 0.0, 2.0, 4.5, 20.0, 0.0, np.zeros((2, 5), dtype=np.float32))
    finally:
        binding.free_obs_env(handle)
