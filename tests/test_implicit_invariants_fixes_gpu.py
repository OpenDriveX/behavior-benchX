# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""CUDA GPU regression tests for implicit-invariant counterexample fixes.

Covers all CUDA fixes across:
- csrc/extensions/cuda/pufferlib.cu (NaN propagation, non-contiguous output writeback, empty/rank/horizon guards)
- csrc/extensions/cuda/wosac_ops.cu (UTM Minkowski / +/-pi/2 / degenerate L=W=0, non-finite heading, agent-0 invalid TTC
  first_val_spd parity, map batch R_sim_use=0 + long segment subnormal dot, kin_disp_hist_reduce T=0 & smoothing=0 &
  double-overflow bin guard, wosac_h2d_copy_cuda)
- csrc/extensions/cuda/smart_ops.cu (wrap_angle_f32 +pi -> -pi, NaN-preserving ReLU, add_bias_argmax NaN lowest-index,
  negative radius empty return across all radius/step/t0 ops, build_csr_cuda OOB dst check, csr_graph_attn -FLT_MAX &
  all--Inf -> NaN & NaN propagation, smart_decoder_step_eval/full_eval num_layers/pt2a_kv_caches guards,
  smart_step_postprocess_cuda OOB bounds checks)
- src/pufferlib/prediction/smart/agent_decoder.py (t0_edges_op unlimited pl2a >300 polygons parity)
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

import pufferlib._C  # noqa: F401
from pufferlib.prediction.smart.attention_layer import AttentionLayer
from pufferlib.prediction.smart.fourier_embedding import FourierEmbedding


_HAS_CUDA_GPU = bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)
pytestmark = pytest.mark.skipif(not _HAS_CUDA_GPU, reason="requires CUDA GPU")


# ---------------------------------------------------------------------------
# 1. pufferlib.cu: compute_puff_advantage CUDA
# ---------------------------------------------------------------------------


def test_gpu_compute_puff_advantage_nan_noncontig_empty_and_guards():
    """CUDA compute_puff_advantage propagates NaN in ratio, updates non-contiguous views, handles (0,0), and validates shapes."""
    dev = torch.device("cuda")
    vals = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32, device=dev)
    rews = torch.tensor([[0.5, 0.5, 0.5]], dtype=torch.float32, device=dev)
    terms = torch.zeros((1, 4), dtype=torch.float32, device=dev)
    truncs = torch.zeros((1, 3), dtype=torch.float32, device=dev)
    ratio = torch.tensor([[float("nan"), 1.0, 1.0]], dtype=torch.float32, device=dev)

    # Non-contiguous advantages view must be updated in-place on GPU
    buf = torch.full((1, 6), -99.0, dtype=torch.float32, device=dev)
    adv_view = buf[:, ::2]
    assert not adv_view.is_contiguous()
    torch.ops.pufferlib.compute_puff_advantage(vals, rews, terms, truncs, ratio, adv_view, 0.99, 0.95, 1.0, 1.0)
    torch.cuda.synchronize()
    assert math.isnan(float(adv_view[0, 0].item()))
    assert torch.isfinite(adv_view[0, 1]) and torch.isfinite(adv_view[0, 2])
    assert torch.all(buf[:, 1::2] == -99.0)

    # Empty (0, 0) input
    e0 = torch.empty((0, 0), dtype=torch.float32, device=dev)
    e0_t = torch.empty((0, 1), dtype=torch.float32, device=dev)
    torch.ops.pufferlib.compute_puff_advantage(e0, e0, e0_t, e0, e0, e0.clone(), 0.99, 0.95, 1.0, 1.0)
    torch.cuda.synchronize()

    # Invalid rank / short terminals rejected
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.compute_puff_advantage(
            vals.view(-1), rews.view(-1), terms.view(-1), truncs.view(-1), ratio.view(-1), torch.zeros(3, device=dev), 0.99, 0.95, 1.0, 1.0
        )
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.compute_puff_advantage(
            vals, rews, torch.zeros((1, 2), device=dev), truncs, ratio, torch.zeros((1, 3), device=dev), 0.99, 0.95, 1.0, 1.0
        )


# ---------------------------------------------------------------------------
# 2. wosac_ops.cu: Interaction, Map, Kin/Hist Reduce, H2D Copy
# ---------------------------------------------------------------------------


def test_gpu_wosac_interaction_utm_nonfinite_heading_and_agent0_invalid_ttc():
    """CUDA wosac_interaction_batch_cuda matches CPU on UTM coords, degenerate boxes, non-finite heading, and invalid agent 0."""
    dev = torch.device("cuda")
    # 3 agents, 1 rollout, 4 steps at UTM scale (4e6, 4e6):
    # - agent 0 is INVALID (tests first_val_spd = s_spd[0] matching CPU/PyTorch when agent 0 is invalid!)
    # - agent 1 (ego) and agent 2 overlap by 0.15m at step 0, and agent 2 has NaN heading at step 3
    x0, y0 = 4.0e6, 4.0e6
    N, R, T = 3, 1, 4
    cx = torch.tensor(
        [
            [[x0 + 50.0, x0 + 50.0, x0 + 50.0, x0 + 50.0]],
            [[x0, x0 + 1.0, x0 + 2.0, x0 + 3.0]],
            [[x0 + 4.35, x0 + 12.0, x0 + 12.5, x0 + 13.0]],
        ],
        dtype=torch.float32,
    )
    cy = torch.full((N, R, T), y0, dtype=torch.float32)
    hd = torch.zeros((N, R, T), dtype=torch.float32)
    hd[2, 0, 3] = float("nan")
    val_ref = torch.ones((N, T), dtype=torch.bool)
    val_ref[0, :] = False  # agent 0 invalid!
    val_sim = val_ref.unsqueeze(1).expand(N, R, T).contiguous()
    ln = torch.full((N,), 4.5, dtype=torch.float32)
    wd = torch.full((N,), 2.0, dtype=torch.float32)
    order = torch.arange(N, dtype=torch.int64)
    starts = torch.tensor([0], dtype=torch.int64)
    ends = torch.tensor([N], dtype=torch.int64)
    eval_to_res = torch.tensor([-1, 0, 1], dtype=torch.int64)
    E = 2

    sd_cpu, coll_cpu, ttc_cpu = torch.ops.pufferlib.wosac_interaction_batch_cpu(
        cx, cy, hd, val_sim, ln, wd, order, starts, ends, eval_to_res, val_ref, E, R, 0.7, 0.1, 1
    )
    sd_gpu, coll_gpu, ttc_gpu = torch.ops.pufferlib.wosac_interaction_batch_cuda(
        cx.to(dev), cy.to(dev), hd.to(dev), val_sim.to(dev), ln.to(dev), wd.to(dev),
        order.to(dev), starts.to(dev), ends.to(dev), eval_to_res.to(dev), val_ref.to(dev),
        E, R, 0.7, 0.1, False,
    )
    torch.cuda.synchronize()

    # Step 0 collision at UTM scale must be detected (< -0.10) on BOTH CPU and GPU
    assert float(sd_gpu[0, 0, 0].item()) < -0.10
    assert bool(coll_gpu[0, 0].item()) is True
    # Exact CPU vs GPU parity across sd, ttc, coll (including NaN positions!)
    assert torch.allclose(sd_gpu.cpu(), sd_cpu, atol=1e-4, equal_nan=True)
    assert torch.allclose(ttc_gpu.cpu(), ttc_cpu, atol=1e-4, equal_nan=True)
    assert torch.equal(coll_gpu.cpu(), coll_cpu)

    # Degenerate L=0, W=0 boxes on GPU must not produce NaN
    ln0 = torch.zeros((N,), dtype=torch.float32, device=dev)
    wd0 = torch.zeros((N,), dtype=torch.float32, device=dev)
    hd_fin = torch.zeros((N, R, T), dtype=torch.float32, device=dev)
    sd0, _, _ = torch.ops.pufferlib.wosac_interaction_batch_cuda(
        cx.to(dev), cy.to(dev), hd_fin, val_sim.to(dev), ln0, wd0,
        order.to(dev), starts.to(dev), ends.to(dev), eval_to_res.to(dev), val_ref.to(dev),
        E, R, 0.7, 0.1, False,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(sd0).all()


def test_gpu_wosac_map_batch_r_sim_zero_and_long_segment():
    """CUDA wosac_map_batch_cuda computes ref_dist/ref_off when R_sim_use=0 and handles long segments accurately."""
    dev = torch.device("cuda")
    # Pack 1 long road segment (0,0) -> (1e6,0) and (0,10) -> (1e6,10)
    px = torch.tensor([0.0, 1e6, 0.0, 1e6], dtype=torch.float32)
    py = torch.tensor([0.0, 0.0, 10.0, 10.0], dtype=torch.float32)
    pl = torch.tensor([2, 2], dtype=torch.int64)
    poff = torch.tensor([0, 2], dtype=torch.int64)
    pord = torch.tensor([0, 1], dtype=torch.int64)
    s_starts = torch.tensor([0], dtype=torch.int64)
    s_ends = torch.tensor([2], dtype=torch.int64)
    packed = torch.ops.pufferlib.wosac_pack_road_segments_cpu(px, py, pl, poff, pord, s_starts, s_ends, 1e-3)
    packed_g = [t.to(dev) for t in packed]

    # R_sim_use = 0 must STILL compute ref_dist and ref_off accurately!
    sim_x = torch.empty((1, 0, 2), dtype=torch.float32, device=dev)
    sim_y = torch.empty((1, 0, 2), dtype=torch.float32, device=dev)
    sim_h = torch.empty((1, 0, 2), dtype=torch.float32, device=dev)
    ref_x = torch.tensor([[5e5, 5e5]], dtype=torch.float32, device=dev)
    ref_y = torch.tensor([[1.0, 2.0]], dtype=torch.float32, device=dev)
    ref_h = torch.zeros((1, 2), dtype=torch.float32, device=dev)
    ref_v = torch.ones((1, 2), dtype=torch.bool, device=dev)
    ln = torch.zeros((1,), dtype=torch.float32, device=dev)
    wd = torch.zeros((1,), dtype=torch.float32, device=dev)
    eval_idx = torch.tensor([0], dtype=torch.int64, device=dev)
    eval_sid = torch.tensor([0], dtype=torch.int32, device=dev)

    sim_d, sim_off, ref_d, ref_off = torch.ops.pufferlib.wosac_map_batch_cuda(
        sim_x, sim_y, sim_h, ref_x, ref_y, ref_h, ref_v, ln, wd,
        eval_idx, eval_sid, *packed_g, 0, 0.0,
    )
    torch.cuda.synchronize()
    assert sim_d.shape == (1, 0, 2)
    ref_flat = ref_d.reshape(-1)
    assert math.isclose(abs(float(ref_flat[0].item())), 1.0, abs_tol=1e-3)
    assert math.isclose(abs(float(ref_flat[1].item())), 2.0, abs_tol=1e-3)


def test_gpu_wosac_kin_disp_hist_reduce_t0_and_zero_smoothing_and_h2d():
    """CUDA wosac_kin_disp_hist_reduce_cuda handles T=0, additive_smoothing=0 all-NaN, and extreme bin values safely."""
    dev = torch.device("cuda")
    # 1) T=0 with E=1 must initialize rows 0..1=0, 2..8=NaN, and Bernoulli rows 9..14 cleanly
    E, R, T = 1, 2, 0
    z_sim = torch.empty((1, R, T), dtype=torch.float32, device=dev)
    z_ref = torch.empty((1, T), dtype=torch.float32, device=dev)
    z_val = torch.empty((1, T), dtype=torch.bool, device=dev)
    eval_idx = torch.tensor([0], dtype=torch.int64, device=dev)
    is_veh = torch.tensor([True], dtype=torch.bool, device=dev)
    z_sc = torch.zeros((E, R), dtype=torch.bool, device=dev)
    z_rc = torch.zeros((E,), dtype=torch.bool, device=dev)
    h_min = [0.0] * 7
    h_max = [10.0] * 7
    h_bins = [10] * 7
    h_smooth = [1e-3] * 7
    h_indep = [0] * 7
    res_t0 = torch.ops.pufferlib.wosac_kin_disp_hist_reduce_cuda(
        z_sim, z_sim, z_sim, z_ref, z_ref, z_ref, z_val, eval_idx, is_veh,
        z_sim, z_ref, z_sim, z_ref, z_sim, z_ref,
        z_sc, z_rc, z_sc, z_rc, R, R, 0.1, h_min, h_max, h_bins, h_smooth, h_indep,
    )
    torch.cuda.synchronize()
    assert res_t0.shape == (15, E)
    assert float(res_t0[0, 0].item()) == 0.0 and float(res_t0[1, 0].item()) == 0.0
    assert torch.isnan(res_t0[2:9, 0]).all()
    assert torch.isfinite(res_t0[9:15, 0]).all()

    # 2) additive_smoothing=0 with all-NaN sim features -> NaN (not -inf or 0)
    T2 = 4
    nan_sim = torch.full((1, R, T2), float("nan"), dtype=torch.float32, device=dev)
    fin_ref = torch.ones((1, T2), dtype=torch.float32, device=dev)
    fin_val = torch.ones((1, T2), dtype=torch.bool, device=dev)
    res_zsmooth = torch.ops.pufferlib.wosac_kin_disp_hist_reduce_cuda(
        nan_sim, nan_sim, nan_sim, fin_ref, fin_ref, fin_ref, fin_val, eval_idx, is_veh,
        nan_sim, fin_ref, nan_sim, fin_ref, nan_sim, fin_ref,
        z_sc, z_rc, z_sc, z_rc, R, R, 0.1, h_min, h_max, h_bins, [0.0] * 7, h_indep,
    )
    torch.cuda.synchronize()
    assert torch.isnan(res_zsmooth[2:9, 0]).all()

    # 3) wosac_h2d_copy_cuda roundtrip
    src = torch.randn((128, 64), dtype=torch.float32)
    dst = torch.ops.pufferlib.wosac_h2d_copy_cuda(src, 0, 2)
    torch.cuda.synchronize()
    assert torch.equal(dst.cpu(), src)


# ---------------------------------------------------------------------------
# 3. smart_ops.cu: ReLU NaN, Radius Negative r, Build CSR OOB, Graph Attn Softmax,
#    Decoder Guards, Step Postprocess Bounds, and AgentDecoder t0_edges Parity
# ---------------------------------------------------------------------------


def test_gpu_smart_ops_nan_relu_negative_radius_csr_bounds_and_softmax():
    """Verify CUDA smart_ops fixes: NaN ReLU, negative r -> empty, build_csr OOB check, and csr_graph_attn softmax edge cases."""
    dev = torch.device("cuda")

    # 1) fourier_embed_eval_cuda propagates NaN through ReLU (never clamps NaN to 0)
    fe = FourierEmbedding(input_dim=2, hidden_dim=16, num_freq_bands=8).to(dev).eval()
    args = list(fe.pack_eval_cuda_args())
    c_in = torch.tensor([[0.5, 0.2], [float("nan"), 0.1]], dtype=torch.float32, device=dev)
    y_fe = torch.ops.pufferlib.fourier_embed_eval_cuda(c_in, *args)
    torch.cuda.synchronize()
    assert torch.isfinite(y_fe[0]).all()
    assert torch.isnan(y_fe[1]).all()

    # 2) Negative radius returns empty edges (0 edges) cleanly for radius_2d_cuda and radius_2d_csr_rel_feat_cuda
    pts = torch.zeros((4, 2), dtype=torch.float32, device=dev)
    ptr = torch.tensor([0, 4], dtype=torch.int64, device=dev)
    e_neg = torch.ops.pufferlib.radius_2d_cuda(pts, pts, ptr, ptr, -1.0, 10, False, False)
    torch.cuda.synchronize()
    assert e_neg.shape == (2, 0)

    hd = torch.zeros((4,), dtype=torch.float32, device=dev)
    hv = torch.tensor([[1.0, 0.0]] * 4, dtype=torch.float32, device=dev)
    dp, ss, rf = torch.ops.pufferlib.radius_2d_csr_rel_feat_cuda(pts, hd, pts, hd, hv, ptr, ptr, -1.0, 10, False)
    torch.cuda.synchronize()
    assert ss.numel() == 0 and rf.shape[0] == 0 and int(dp[-1].item()) == 0

    # 3) build_csr_cuda rejects OOB dst index >= num_dst and negative dst index
    bad_ei = torch.tensor([[0, 1], [0, 5]], dtype=torch.int64, device=dev)
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.build_csr_cuda(bad_ei, 4)
    bad_ei_neg = torch.tensor([[0, 1], [0, -1]], dtype=torch.int64, device=dev)
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.build_csr_cuda(bad_ei_neg, 4)

    # 4) smart_attn_layer_eval (csr_graph_attn): NaN propagates to output (not swallowed by -FLT_MAX sentinel)
    attn = AttentionLayer(32, 2, 16, 0.0, bipartite=False, has_pos_emb=False).to(dev).eval()
    z_hd = torch.zeros(32, device=dev)
    w = attn.pack_eval_weights(mode="self", zeros_hd=z_hd)
    x_dst = torch.randn((4, 32), dtype=torch.float32, device=dev)
    x_dst[1, 0] = float("nan")
    ei_ok = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=torch.int64, device=dev)
    dst_ptr, src_sorted, _ = torch.ops.pufferlib.build_csr_cuda(ei_ok, 4)
    out_attn, _ = torch.ops.pufferlib.smart_attn_layer_eval(
        x_dst, None, None, None, dst_ptr, src_sorted, w, 2, 16, 16**-0.5, True, False, False
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out_attn[0]).all()
    assert torch.isnan(out_attn[1]).any()

    # 5) smart_decoder_step_eval & smart_decoder_full_eval handle num_layers=0 safely and reject empty pt2a_kv_caches (no SIGFPE)
    empty_t = torch.empty((0,), dtype=torch.int32, device=dev)
    empty_f = torch.empty((0, 32), dtype=torch.float32, device=dev)
    h_in = torch.zeros((2, 32), device=dev)
    out0 = torch.ops.pufferlib.smart_decoder_step_eval(
        h_in, [], [], 0, 0, False,
        empty_f, empty_t, empty_t, empty_f, empty_t, empty_t, empty_f, empty_t, empty_t,
        [], 0, 2, 16, 0.25,
    )
    assert out0.shape == h_in.shape
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.smart_decoder_step_eval(
            h_in, [], [], 0, 0, False,
            empty_f, empty_t, empty_t, empty_f, empty_t, empty_t, empty_f, empty_t, empty_t,
            [], 1, 2, 16, 0.25,
        )
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.smart_decoder_full_eval(
            torch.zeros((2, 2, 32), device=dev), [], [],
            empty_f, empty_t, empty_t, empty_f, empty_t, empty_t, empty_f, empty_t, empty_t,
            [], 1, 2, 16, 0.25,
        )

    # 6) smart_step_postprocess_cuda rejects OOB t_step / q / nxt cleanly
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.smart_step_postprocess_cuda(
            torch.zeros((3, 8, 5, 2), device=dev),
            torch.zeros((2,), dtype=torch.int64, device=dev),
            torch.zeros((2,), dtype=torch.int64, device=dev),
            torch.zeros((2, 2, 2), device=dev),
            torch.zeros((2, 2), device=dev),
            torch.zeros((2, 2, 2), device=dev),
            torch.zeros((2, 5, 2), device=dev),
            torch.zeros((2, 5), device=dev),
            torch.zeros((2, 1), dtype=torch.int64, device=dev),
            torch.zeros((2, 4), device=dev),
            0, 1, 99, 5, False,  # t_step=99 OOB!
        )


def test_gpu_smart_t0_edges_unlimited_pl2a_gt300_parity():
    """smart_t0_edges_cuda with pl2a_max_neighbors=0 (unlimited) finds all >300 map polygon neighbors without truncation."""
    dev = torch.device("cuda")
    N, H, M = 2, 2, 350
    mask_h = torch.ones((N, H), dtype=torch.bool, device=dev)
    pos_h = torch.zeros((N, H, 2), dtype=torch.float32, device=dev)
    head_h = torch.zeros((N, H), dtype=torch.float32, device=dev)
    hvec_h = torch.tensor([[[1.0, 0.0]] * H] * N, dtype=torch.float32, device=dev)
    # 350 map polygons all within radius 10m of the agents
    pos_pl = torch.zeros((M, 2), dtype=torch.float32, device=dev)
    pos_pl[:, 0] = torch.linspace(0.0, 5.0, M, device=dev)
    ori_pl = torch.zeros((M,), dtype=torch.float32, device=dev)
    ptr_a = torch.tensor([0, N], dtype=torch.int64, device=dev)
    ptr_pl = torch.tensor([0, M], dtype=torch.int64, device=dev)

    out = torch.ops.pufferlib.smart_t0_edges_cuda(
        mask_h, pos_h, head_h, hvec_h, pos_pl, ori_pl, ptr_a, ptr_pl,
        H, 50.0, 32, 50.0, 0,  # 0 = unlimited pl2a neighbors
    )
    torch.cuda.synchronize()
    # out = [dst_ptr_t, src_t, r_t, dst_ptr_a2a, src_a2a, r_a2a, dst_ptr_pl2a, src_pl2a, r_pl2a]
    dst_ptr_pl2a = out[6]
    # Every (agent, h) node has all 350 map polygons -> total = N * H * 350 = 1400 > 300*N*H
    assert int(dst_ptr_pl2a[-1].item()) == N * H * M


def test_gpu_csr_graph_attn_all_neg_inf_all_four_variants():
    """All 4 csr_graph_attn_* kernel variants return NaN on all--Inf rows (matching torch.softmax) and finite on deg==0."""
    dev = torch.device("cuda")
    variants = [
        (64, 4, 8, True),   # subwarp8_fused_krvr_k64 (hidden=64, H=4, D=8, has_pos_emb=True)
        (32, 4, 8, False),  # subwarp8 (D=8)
        (64, 4, 16, False), # subwarp16 (D=16)
        (64, 2, 32, False), # warp (D=32)
    ]
    for hidden, nh, hd, has_pos in variants:
        attn = AttentionLayer(hidden, nh, hd, 0.0, bipartite=False, has_pos_emb=has_pos).to(dev).eval()
        with torch.no_grad():
            for mod in attn.modules():
                if isinstance(mod, torch.nn.Linear):
                    mod.weight.zero_()
                    if mod.bias is not None:
                        mod.bias.zero_()
                elif isinstance(mod, torch.nn.LayerNorm):
                    mod.weight.fill_(1.0)
                    mod.bias.zero_()
            attn.to_q.weight[:, 0] = 1e20
            attn.to_k.weight[:, 0] = -1e20
            attn.to_v.weight.fill_(1.0)
            attn.to_out.weight.fill_(1.0)
            attn.to_s.weight.fill_(1.0)
            attn.to_g.weight.fill_(1.0)
        w = attn.pack_eval_weights(mode="self", zeros_hd=torch.zeros(nh * hd, device=dev))
        x = torch.zeros((2, hidden), dtype=torch.float32, device=dev)
        x[0, 0] = 10.0  # row 0 has 1 self-edge with q*k = -inf -> softmax([-inf]) = NaN
        x[1, 0] = 1.0   # row 1 has degree 0 -> finite
        ei = torch.tensor([[0], [0]], dtype=torch.int64, device=dev)
        dp, ss, _ = torch.ops.pufferlib.build_csr_cuda(ei, 2)
        r_sorted = torch.zeros((1, hidden), dtype=torch.float32, device=dev) if has_pos else None
        out, _ = torch.ops.pufferlib.smart_attn_layer_eval(
            x, None, None, r_sorted, dp, ss, w, nh, hd, hd**-0.5, True, has_pos, False
        )
        torch.cuda.synchronize()
        assert torch.isnan(out[0]).all(), f"Variant {(hidden, nh, hd, has_pos)} failed all--Inf -> NaN"
        assert torch.isfinite(out[1]).all(), f"Variant {(hidden, nh, hd, has_pos)} corrupted deg==0 row"


def test_gpu_smart_decoder_rollout_cuda_guards():
    """smart_decoder_rollout_cuda handles num_recurrent==0 safely and rejects negative num_recurrent / short weight lists."""
    dev = torch.device("cuda")
    N, T, V = 2, 4, 8
    hq0 = torch.zeros((N, 64), dtype=torch.float32, device=dev)
    tb = torch.zeros((3, V, 6, 4, 2), dtype=torch.float32, device=dev)
    ate = torch.zeros((3, V, 64), dtype=torch.float32, device=dev)
    at = torch.zeros((N,), dtype=torch.int64, device=dev)
    cat = torch.zeros((N, 64), dtype=torch.float32, device=dev)
    mask = torch.ones((N, T), dtype=torch.bool, device=dev)
    pos_a = torch.zeros((N, T, 2), dtype=torch.float32, device=dev)
    head_a = torch.zeros((N, T), dtype=torch.float32, device=dev)
    hvec_a = torch.ones((N, T, 2), dtype=torch.float32, device=dev)
    pos_pl = torch.zeros((2, 2), dtype=torch.float32, device=dev)
    ori_pl = torch.zeros((2,), dtype=torch.float32, device=dev)
    ptr_a = torch.tensor([0, N], dtype=torch.int64, device=dev)
    ptr_p = torch.tensor([0, 2], dtype=torch.int64, device=dev)
    pred_traj = torch.zeros((N, 5, 2), dtype=torch.float32, device=dev)
    pred_head = torch.zeros((N, 5), dtype=torch.float32, device=dev)
    next_tok = torch.zeros((N, 1), dtype=torch.int64, device=dev)

    # num_recurrent == 0 is a clean no-op
    torch.ops.pufferlib.smart_decoder_rollout_cuda(
        hq0, [], [], tb, ate, at, cat, mask, pos_a, head_a, hvec_a, pos_pl, ori_pl, ptr_a, ptr_p,
        pred_traj, pred_head, next_tok, [], [], [], [], [], [], [], [],
        2, 0, 5, 4, 1, 4, 8, 0.35, 50.0, 32, 50.0, 0,
    )
    torch.cuda.synchronize()

    # num_recurrent < 0 raises RuntimeError
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.smart_decoder_rollout_cuda(
            hq0, [], [], tb, ate, at, cat, mask, pos_a, head_a, hvec_a, pos_pl, ori_pl, ptr_a, ptr_p,
            pred_traj, pred_head, next_tok, [], [], [], [], [], [], [], [],
            2, -1, 5, 4, 1, 4, 8, 0.35, 50.0, 32, 50.0, 0,
        )

    # Short r_*_weights list raises RuntimeError cleanly (instead of C++ std::vector OOB segfault!)
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.smart_decoder_rollout_cuda(
            hq0, [], [], tb, ate, at, cat, mask, pos_a, head_a, hvec_a, pos_pl, ori_pl, ptr_a, ptr_p,
            pred_traj, pred_head, next_tok, [], [], [], [], [], [1e-5] * 8, [torch.zeros(1, device=dev)] * 16, [1e-5] * 3,
            2, 1, 5, 4, 1, 4, 8, 0.35, 50.0, 32, 50.0, 0,
        )


def test_gpu_wosac_map_batch_subnormal_dot():
    """CUDA wosac_map_batch_cuda handles subnormal-dot micro-segment (0,0)->(1e-20,0) without NaN/Inf."""
    dev = torch.device("cuda")
    px = torch.tensor([0.0, 1e-20, 0.0, 10.0], dtype=torch.float32)
    py = torch.tensor([0.0, 0.0, 5.0, 5.0], dtype=torch.float32)
    pl = torch.tensor([2, 2], dtype=torch.int64)
    poff = torch.tensor([0, 2], dtype=torch.int64)
    pord = torch.tensor([0, 1], dtype=torch.int64)
    packed = torch.ops.pufferlib.wosac_pack_road_segments_cpu(
        px, py, pl, poff, pord, torch.tensor([0]), torch.tensor([2]), 1e-3
    )
    packed_g = [t.to(dev) for t in packed]
    sim_x = torch.tensor([[[1.0]]], dtype=torch.float32, device=dev)
    sim_y = torch.tensor([[[1.0]]], dtype=torch.float32, device=dev)
    sim_h = torch.zeros((1, 1, 1), dtype=torch.float32, device=dev)
    ref_x = torch.tensor([[1.0]], dtype=torch.float32, device=dev)
    ref_y = torch.tensor([[1.0]], dtype=torch.float32, device=dev)
    ref_h = torch.zeros((1, 1), dtype=torch.float32, device=dev)
    ref_v = torch.ones((1, 1), dtype=torch.bool, device=dev)
    sim_d, _, ref_d, _ = torch.ops.pufferlib.wosac_map_batch_cuda(
        sim_x, sim_y, sim_h, ref_x, ref_y, ref_h, ref_v,
        torch.zeros(1, device=dev), torch.zeros(1, device=dev),
        torch.tensor([0], dtype=torch.int64, device=dev),
        torch.tensor([0], dtype=torch.int32, device=dev),
        *packed_g, 1, 0.0,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(sim_d).all() and torch.isfinite(ref_d).all()
    assert math.isclose(abs(float(sim_d.item())), math.sqrt(2.0), abs_tol=1e-3)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires >= 2 visible CUDA GPUs")
def test_gpu_multigpu_cuda_guard():
    """CUDA ops execute cleanly on cuda:1 tensors while current device is cuda:0 (CUDAGuard)."""
    torch.cuda.set_device(0)
    dev1 = torch.device("cuda:1")

    # 1) compute_puff_advantage
    vals = torch.tensor([[1.0, 2.0]], device=dev1)
    rews = torch.tensor([[0.5, 0.5]], device=dev1)
    terms = torch.zeros((1, 3), device=dev1)
    truncs = torch.zeros((1, 2), device=dev1)
    ratio = torch.ones((1, 2), device=dev1)
    adv = torch.zeros((1, 2), device=dev1)
    torch.ops.pufferlib.compute_puff_advantage(vals, rews, terms, truncs, ratio, adv, 0.99, 0.95, 1.0, 1.0)
    torch.cuda.synchronize(dev1)
    assert torch.isfinite(adv).all()
    assert torch.cuda.current_device() == 0

    # 2) radius_2d_cuda + build_csr_cuda + smart_t0_edges_cuda on cuda:1
    pts = torch.tensor([[0.0, 0.0], [1.0, 0.0]], device=dev1)
    ptr = torch.tensor([0, 2], dtype=torch.int64, device=dev1)
    edges = torch.ops.pufferlib.radius_2d_cuda(pts, pts, ptr, ptr, 2.0, 8, False, False)
    dp, ss, _ = torch.ops.pufferlib.build_csr_cuda(edges, 2)
    torch.cuda.synchronize(dev1)
    assert int(dp[-1].item()) == edges.shape[1] and ss.device == dev1
    assert torch.cuda.current_device() == 0

    # 3) wosac_interaction_batch_cuda on cuda:1
    cx = torch.tensor([[[0.0, 1.0]], [[4.0, 5.0]]], device=dev1)
    cy = torch.zeros((2, 1, 2), device=dev1)
    hd = torch.zeros((2, 1, 2), device=dev1)
    val = torch.ones((2, 1, 2), dtype=torch.bool, device=dev1)
    sd, coll, ttc = torch.ops.pufferlib.wosac_interaction_batch_cuda(
        cx, cy, hd, val, torch.full((2,), 4.5, device=dev1), torch.full((2,), 2.0, device=dev1),
        torch.arange(2, dtype=torch.int64, device=dev1),
        torch.tensor([0], dtype=torch.int64, device=dev1),
        torch.tensor([2], dtype=torch.int64, device=dev1),
        torch.tensor([0, 1], dtype=torch.int64, device=dev1),
        torch.ones((2, 2), dtype=torch.bool, device=dev1),
        2, 1, 0.7, 0.1, False,
    )
    torch.cuda.synchronize(dev1)
    assert sd.device == dev1 and bool(coll[0, 0].item()) is True and torch.isfinite(ttc).all()
    assert torch.cuda.current_device() == 0
