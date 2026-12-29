"""Comprehensive regression & edge-case tests for boost non-model evaluation optimizations.

Covers:
1. Lazy C-backed ``env.get_state()`` list subclasses (protocols, COW, NaN equality, lifetime safety).
2. Fused C++ SMART closed-loop builders, ``BatchSMARTController``, and ``_WavefrontSMARTAdapter``.
3. Staged WOSAC rollout recorder & parallel C getters (continuous/discrete, wrapped envs, sim_valid).
4. WOSAC FP64 ADE/minADE precision, ``WosacSpatialGrid`` (nv > 128) 0-ULP parity, and fused
   ``wosac_histogram_ll_reduce_mt_cpu`` + single-scenario internal multi-threading.
5. Zero-copy custom traffic selectors in ``Evaluator`` wavefront and ``run_batched``.
"""

from __future__ import annotations

import copy
import functools
import json
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch

from pufferlib.evaluation import Evaluator, EvaluatorConfig
from pufferlib.evaluation.config import ActionConfig
from pufferlib.ocean.benchmark import metrics as wosac_metrics
from pufferlib.ocean.benchmark.eval_realism import collect_custom_policy_rollouts
from pufferlib.ocean.benchmark.evaluator import WOSACEvaluator
from pufferlib.ocean.drive import binding
from pufferlib.ocean.drive.drive import Drive, save_map_binary
from pufferlib.planning.base import BasePlanner, BatchPlanner
from pufferlib.planning.registry import create_traffic_controller
from pufferlib.planning.smart import (
    BatchSMARTController,
    SMARTConfig,
    SMARTPlanner,
)
from pufferlib.prediction.map_tokenizer import load_map_codebook
from pufferlib.prediction.trajectory_tokenizer import load_motion_codebook


def _make_synthetic_map(
    map_idx: int,
    n_agents: int = 6,
    traj_len: int = 91,
    *,
    include_ped_cyc: bool = False,
    zero_valid_ego: bool = False,
) -> dict:
    """Create a deterministic self-contained binary map dict with roads and agents."""
    objects = []
    for a in range(n_agents):
        base_x = 10.0 * a + float(map_idx) * 3.0
        base_y = 4.0 * (a % 3)
        spd = 2.0 + 0.5 * (a % 4)
        pos = [{"x": base_x + spd * 0.1 * t, "y": base_y, "z": 0.0} for t in range(traj_len)]
        vel = [{"x": spd, "y": 0.0, "z": 0.0} for _ in range(traj_len)]
        valid = [0] * traj_len if (zero_valid_ego and a == 0) else [1] * traj_len
        if include_ped_cyc and a == 1:
            otype = "pedestrian"
            w, l = 0.8, 0.8
        elif include_ped_cyc and a == 2:
            otype = "cyclist"
            w, l = 0.9, 1.8
        else:
            otype = "vehicle"
            w, l = 2.0, 4.5
        objects.append(
            {
                "id": a + 1,
                "type": otype,
                "position": pos,
                "velocity": vel,
                "heading": [0.0] * traj_len,
                "valid": valid,
                "width": w,
                "length": l,
                "height": 1.6,
                "goalPosition": {"x": base_x + 40.0, "y": base_y, "z": 0.0},
                "mark_as_expert": 0,
            }
        )
    roads = [
        {
            "id": 100,
            "type": "lane",
            "map_element_id": 2,
            "geometry": [{"x": float(x), "y": 0.0, "z": 0.0} for x in range(-10, 120, 5)],
            "exit_lanes": [],
        },
        {
            "id": 101,
            "type": "road_edge",
            "map_element_id": 15,
            "geometry": [{"x": float(x), "y": -6.0, "z": 0.0} for x in range(-10, 120, 5)],
            "exit_lanes": [],
        },
        {
            "id": 102,
            "type": "road_edge",
            "map_element_id": 15,
            "geometry": [{"x": float(x), "y": 14.0, "z": 0.0} for x in range(-10, 120, 5)],
            "exit_lanes": [],
        },
    ]
    return {
        "metadata": {
            "sdc_track_index": 0,
            "tracks_to_predict": [{"track_index": i} for i in range(min(3, n_agents))],
        },
        "objects": objects,
        "roads": roads,
    }


def _write_split(tmp_path: Path, split: str, n_maps: int = 4, n_agents: int = 6, **kwargs) -> Path:
    split_dir = tmp_path / split
    split_dir.mkdir(parents=True, exist_ok=True)
    for m in range(n_maps):
        save_map_binary(
            _make_synthetic_map(m, n_agents=n_agents, **kwargs),
            str(split_dir / f"map_{m:06d}.bin"),
            unique_map_id=m + 100,
            trajectory_length=91,
        )
    return tmp_path


class _ZeroSmartModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))

    def inference(self, data, greedy=True, temperature=1.0, max_steps=80):
        n = int(data["agent"]["position"].shape[0])
        return {"pred_traj": torch.zeros(n, 80, 2), "pred_head": torch.zeros(n, 80)}


class _SingleGraphOnlySmartModel(torch.nn.Module):
    """Custom model that rejects batched Batch inputs (asserts int av_index) to test graceful fallback."""

    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))
        self.single_calls = 0

    def inference(self, data, greedy=True, temperature=1.0, max_steps=80):
        if torch.is_tensor(data["agent"]["av_index"]):
            raise TypeError("single-graph model expects scalar int av_index")
        self.single_calls += 1
        n = int(data["agent"]["position"].shape[0])
        return {"pred_traj": torch.zeros(n, 80, 2), "pred_head": torch.zeros(n, 80)}


def test_lazy_get_state_protocols_cow_and_lifetime(tmp_path: Path, monkeypatch):
    """Verify BbxEntityList / BbxFloatList / BbxIntList full Python list semantics & lifetime safety."""
    data_root = _write_split(tmp_path, "testing", n_maps=2, n_agents=8)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(data_root))

    env = Drive(
        num_maps=1,
        map_ids=[0],
        split="testing",
        control_mode="control_evaluation",
        init_mode="create_all_valid",
        episode_length=91,
        action_type="continuous",
        num_agents=16,
    )
    env.reset()
    st = env.get_state()
    if isinstance(st, list):
        st = st[0]

    ents = st["entities"]
    assert isinstance(ents, list)
    assert len(ents) >= 8

    # Inline-to-heap slot cache spill (> 4 entities accessed)
    accessed = [ents[i] for i in range(min(8, len(ents)))]
    assert len(accessed) == min(8, len(ents))
    # Repeated access returns identical dict object from cache
    assert ents[0] is accessed[0]
    assert ents[5] is accessed[5]
    assert ents[-1] is ents[len(ents) - 1]

    e0 = ents[0]
    tx = e0["traj_x"]
    tv = e0["traj_valid"]
    assert isinstance(tx, list)
    assert isinstance(tv, list)
    assert len(tx) == 91
    assert len(tv) == 91

    # Numeric conversions preserve float64 / int64
    arr_x = np.asarray(tx)
    arr_v = np.asarray(tv)
    assert arr_x.dtype == np.float64
    assert arr_v.dtype == np.int64
    assert torch.tensor(tx).shape == (91,)

    # Standard list protocols: slicing, negative indexing, reversed, in, index, count, +, *, comparisons
    plain_tx = list(tx)
    plain_tv = list(tv)
    assert tx == plain_tx
    assert plain_tx == tx
    assert not (tx != plain_tx)
    assert tx[1:10:2] == plain_tx[1:10:2]
    assert tx[::-1] == plain_tx[::-1]
    assert list(reversed(tx)) == list(reversed(plain_tx))
    assert tx[-1] == plain_tx[-1]
    assert plain_tx[0] in tx
    assert tx.index(plain_tx[3]) == plain_tx.index(plain_tx[3])
    assert tx.count(plain_tx[0]) == plain_tx.count(plain_tx[0])
    assert (tx + [99.5]) == (plain_tx + [99.5])
    assert ([99.5] + tx) == ([99.5] + plain_tx)
    assert ([7] + tv) == ([7] + plain_tv)
    assert ([] + ents) == list(ents)
    assert ([{"extra": 1}] + ents) == ([{"extra": 1}] + list(ents))
    assert (tx + tv) == (plain_tx + plain_tv)
    with pytest.raises(TypeError):
        _ = tx + (1.0,)
    with pytest.raises(TypeError):
        _ = (1.0,) + tx
    assert (tv * 2) == (plain_tv * 2)
    assert (2 * tv) == (2 * plain_tv)
    assert (tx[:3] < [plain_tx[0] + 1.0]) is True

    # Serialization & deep copy
    assert json.loads(json.dumps(tx)) == plain_tx
    assert json.loads(json.dumps(e0))["x"] == e0["x"]
    assert copy.deepcopy(tx) == plain_tx
    assert pickle.loads(pickle.dumps(tx)) == plain_tx
    assert pickle.loads(pickle.dumps(tv)) == plain_tv

    # Copy-on-write mutation isolation: mutating returned lists must not corrupt simulator state
    tx.append(1234.5)
    assert len(tx) == 92 and tx[-1] == 1234.5
    popped = tv.pop()
    assert popped == plain_tv[-1] and len(tv) == 90
    tx.reverse()
    assert tx[0] == 1234.5
    ents.append({"custom": 1})
    assert ents[-1] == {"custom": 1}

    # Fresh get_state() must be uncorrupted
    st2 = env.get_state()
    if isinstance(st2, list):
        st2 = st2[0]
    assert len(st2["entities"][0]["traj_x"]) == 91
    assert len(st2["entities"][0]["traj_valid"]) == 91

    # Lifetime safety: snapshot captured before step() and env.close() remains valid afterward
    snap_st = env.get_state()
    if isinstance(snap_st, list):
        snap_st = snap_st[0]
    snap_ents = snap_st["entities"]
    snap_x0 = snap_ents[0]["x"]
    snap_tx0 = snap_ents[0]["traj_x"][0]
    env.step(np.zeros((env.num_agents, 2), dtype=np.float32))
    env.close()

    # Access untouched entities & trajectory elements AFTER env.close() -> must not crash or corrupt
    assert snap_ents[0]["x"] == snap_x0
    assert snap_ents[0]["traj_x"][0] == snap_tx0
    assert len(list(snap_ents[6]["traj_x"])) == 91
    assert json.loads(json.dumps(snap_ents[7]))["length"] > 0


def test_smart_cpp_hetero_data_parity_edge_cases(tmp_path: Path, monkeypatch):
    """Verify C++ SMART closed-loop builder matches Python fallback bit-for-bit on edge cases."""
    import pufferlib.planning.smart as sm

    data_root = _write_split(tmp_path, "testing", n_maps=1, n_agents=6, include_ped_cyc=True)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(data_root))

    env = Drive(
        num_maps=1,
        map_ids=[0],
        split="testing",
        control_mode="control_evaluation",
        init_mode="create_all_valid",
        episode_length=91,
        action_type="continuous",
        num_agents=16,
    )
    env.reset()
    dm = _ZeroSmartModel()
    mcb = load_map_codebook()
    mot = load_motion_codebook()
    scfg = SMARTConfig(device="cpu", greedy=True, repredict_interval=5)
    p = SMARTPlanner(
        env, 0, np.array([-1.0, -1.0]), np.array([1.0, 1.0]), scfg,
        model=dm, motion_codebook_data=mot, map_codebook=mcb, map_env_index=0,
    )
    p._load_map()

    # Craft rich history hitting EVERY edge case:
    # - agent 0 (ego): heading jump > 1.0 rad across +/-pi + huge jump (>2.0m codebook fallback)
    # - agent 1 (pedestrian): leading invalid frames (back-fill) + middle gap (forward-fill)
    # - agent 2 (cyclist): normal valid motion
    # - agent 3: despawned at last hist step (filtered out)
    # - agent 4: valid at last hist step only
    p.history.clear()
    N = 5
    T_hist = scfg.num_historical_steps
    p.history.num_agents = N
    p.history.num_steps = T_hist
    p.history.width[:N] = [2.0, 0.8, 0.9, 2.0, 2.0]
    p.history.length[:N] = [4.5, 0.8, 1.8, 4.5, 4.5]
    p.history.agent_type[:N] = [1, 2, 3, 1, 1]

    for t in range(T_hist):
        # Agent 0: jumps 20m at t=5 (triggers >2m codebook fallback) + heading jump >1.5 rad
        p.history.position[0, t] = [100.0 + t * 5.0, 20.0 + (20.0 if t >= 5 else 0.0)]
        p.history.heading[0, t] = 3.0 if t % 2 == 0 else -1.0
        p.history.valid[0, t] = True
        # Agent 1: invalid at t=0,1 and t=4
        p.history.position[1, t] = [50.0 + t * 0.3, -10.0]
        p.history.heading[1, t] = 0.2
        p.history.valid[1, t] = t not in (0, 1, 4)
        # Agent 2: cyclist smooth curve
        p.history.position[2, t] = [10.0 + t * 0.6, 5.0 + 0.1 * t]
        p.history.heading[2, t] = 0.15
        p.history.valid[2, t] = True
        # Agent 3: despawned at t = T_hist - 1 -> excluded
        p.history.position[3, t] = [0.0, 0.0]
        p.history.valid[3, t] = t < T_hist - 1
        # Agent 4: valid only at last step
        p.history.position[4, t] = [30.0, 30.0]
        p.history.valid[4, t] = t == T_hist - 1

    sm._get_smart_cl_cpp_ops()
    saved_ops = sm._SMART_CL_CPP_OPS

    # Case A: normal map + edge-case agents
    d_cpp = p._build_hetero_data()
    cp_cpp = p._center_pos.copy()
    vm_cpp = p._valid_agent_map.copy()

    sm._SMART_CL_CPP_OPS = (None,) * 6
    try:
        d_py = p._build_hetero_data()
        cp_py = p._center_pos.copy()
        vm_py = p._valid_agent_map.copy()
    finally:
        sm._SMART_CL_CPP_OPS = saved_ops

    assert np.array_equal(cp_cpp, cp_py)
    assert np.array_equal(vm_cpp, vm_py)
    for store_k in ("agent", "pt_token"):
        assert set(d_cpp[store_k].keys()) == set(d_py[store_k].keys())
        for k in d_py[store_k].keys():
            a, b = d_cpp[store_k][k], d_py[store_k][k]
            if torch.is_tensor(a):
                assert torch.equal(a, b), f"{store_k}[{k}] mismatch: max={(a.float() - b.float()).abs().max()}"
            else:
                assert a == b

    # Case B: ego valid_mask ALL False (must preserve raw historical positions, NOT zero!) + map_data=None
    p.history.valid[0, :T_hist] = False
    p.history.position[0, T_hist - 1] = [-1234.5, 5678.25]
    p.map_data = None
    d_cpp2 = p._build_hetero_data()
    cp_cpp2 = p._center_pos.copy()

    sm._SMART_CL_CPP_OPS = (None,) * 6
    try:
        d_py2 = p._build_hetero_data()
        cp_py2 = p._center_pos.copy()
    finally:
        sm._SMART_CL_CPP_OPS = saved_ops

    assert np.array_equal(cp_cpp2, cp_py2)
    assert np.allclose(cp_cpp2, [-1234.5, 5678.25])
    assert "pt_token" not in d_cpp2 and "pt_token" not in d_py2
    for k in d_py2["agent"].keys():
        a, b = d_cpp2["agent"][k], d_py2["agent"][k]
        if torch.is_tensor(a):
            assert torch.equal(a, b), f"all-invalid ego agent[{k}] mismatch"
        else:
            assert a == b

    env.close()


def test_smart_batch_and_wavefront_adapter_parity_and_fallback(tmp_path: Path, monkeypatch):
    """Verify BatchSMARTController & _WavefrontSMARTAdapter bit-exact parity + custom model fallback."""
    import pufferlib.planning.smart as sm

    data_root = _write_split(tmp_path, "testing", n_maps=4, n_agents=6, include_ped_cyc=True)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(data_root))

    dm = _ZeroSmartModel()
    mcb = load_map_codebook()
    mot = load_motion_codebook()
    ac = ActionConfig()
    ac_lb, ac_ub = ac.bounds
    scfg = SMARTConfig(device="cpu", greedy=True, repredict_interval=5)

    # 1. BatchSMARTController fast vs fallback across 2 rollouts
    def _run_batch_ctrl(use_fast: bool) -> list[np.ndarray]:
        env = Drive(
            num_maps=4, map_ids=[0, 1, 2, 3], split="testing",
            control_mode="control_wosac", init_mode="create_all_valid",
            init_steps=10, episode_length=91, action_type="continuous",
            goal_behavior=3, collision_behavior=0, offroad_behavior=0,
            max_controlled_agents=-1, num_workers=2,
        )
        obs, _ = env.reset()
        planners = [
            SMARTPlanner(env, 0, ac_lb, ac_ub, scfg, model=dm, motion_codebook_data=mot, map_codebook=mcb, map_env_index=i)
            for i in range(4)
        ]
        ctrl = BatchSMARTController(planners, dm, torch.device("cpu"), greedy=True, inference_chunk_size=2)
        sm._get_smart_cl_cpp_ops()
        saved = sm._SMART_CL_CPP_OPS
        if not use_fast:
            sm._SMART_CL_CPP_OPS = (None,) * 6
        outs = []
        try:
            for _r in range(2):
                obs, _ = env.reset()
                ctrl.reset()
                for s in range(15):
                    acts = ctrl.step(s, env, obs)
                    outs.append(acts.copy())
                    obs, _, _, _, _ = env.step(acts)
        finally:
            sm._SMART_CL_CPP_OPS = saved
            env.close()
        return outs

    fast_acts = _run_batch_ctrl(True)
    slow_acts = _run_batch_ctrl(False)
    for fa, sa in zip(fast_acts, slow_acts):
        assert np.array_equal(fa, sa)

    # 2. Evaluator.run() wavefront _WavefrontSMARTAdapter vs batch_size=1 single-map baseline
    traffic_cfg = {"eval": {"episode_length": 30}, "traffic": {"type": "idm", "idm": {"target_velocity": 15.0}}}
    other_fac = functools.partial(create_traffic_controller, traffic_cfg)

    def _ego_fac(model):
        def _make(env, action_config, other_planner, ego_idx):
            return SMARTPlanner(
                env, ego_idx, ac_lb, ac_ub, scfg, model=model,
                motion_codebook_data=mot, map_codebook=mcb,
            )
        return _make

    cfg_wf = EvaluatorConfig(
        split="testing", output_dir=str(tmp_path / "out_wf"),
        episode_length=30, goal_behavior=1, batch_size=4, num_workers=1,
    )
    cfg_seq = EvaluatorConfig(
        split="testing", output_dir=str(tmp_path / "out_seq"),
        episode_length=30, goal_behavior=1, batch_size=1, num_workers=1,
    )
    ev_wf = Evaluator(cfg_wf, _ego_fac(dm), other_fac)
    ev_seq = Evaluator(cfg_seq, _ego_fac(dm), other_fac)
    ev_wf.run([0, 1, 2, 3])
    ev_seq.run([0, 1, 2, 3])
    for m_wf, m_seq in zip(ev_wf.all_metrics, ev_seq.all_metrics):
        assert m_wf.map_id == m_seq.map_id
        assert m_wf.num_steps == m_seq.num_steps
        assert np.isclose(m_wf.total_reward, m_seq.total_reward, atol=1e-6, rtol=1e-6)
        assert m_wf.collision_rate == m_seq.collision_rate
        assert m_wf.offroad_rate == m_seq.offroad_rate

    # 3. Single-graph-only custom model triggers graceful step-0 fallback without crashing
    sg_model = _SingleGraphOnlySmartModel()
    cfg_fb = EvaluatorConfig(
        split="testing", output_dir=str(tmp_path / "out_fb"),
        episode_length=20, goal_behavior=1, batch_size=4, num_workers=1,
    )
    ev_fb = Evaluator(cfg_fb, _ego_fac(sg_model), other_fac)
    ev_fb.run([0, 1, 2, 3])
    assert len(ev_fb.all_metrics) == 4
    assert sg_model.single_calls > 0


def test_wosac_staged_recorder_and_parallel_getters(tmp_path: Path, monkeypatch):
    """Verify staged WOSAC recorder parity (obs ON/OFF, wrapped env, sim_valid) & parallel C getters."""
    data_root = _write_split(tmp_path, "testing", n_maps=10, n_agents=6)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(data_root))

    # 1. Parallel getters (num_workers=1 vs num_workers=4) bit-exact parity
    def _fetch_getters(nw: int):
        env = Drive(
            num_maps=10, map_ids=list(range(10)), split="testing",
            control_mode="control_wosac", init_mode="create_all_valid",
            episode_length=91, action_type="continuous", num_agents=100, num_workers=nw,
        )
        env.reset()
        gt = env.get_ground_truth_trajectories()
        st = env.get_global_agent_state()
        re = env.get_road_edge_polylines()
        env.close()
        return gt, st, re

    gt1, st1, re1 = _fetch_getters(1)
    gt4, st4, re4 = _fetch_getters(4)
    for k in gt1:
        assert np.array_equal(gt1[k], gt4[k]), f"gt[{k}] mismatch"
    for k in st1:
        assert np.array_equal(st1[k], st4[k]), f"st[{k}] mismatch"
    for k in re1:
        assert np.array_equal(re1[k], re4[k]), f"re[{k}] mismatch"

    # 2. Staged recorder parity vs direct vec_wosac_commit_rollout sim_valid edge cases
    T, N, R = 10, 4, 2
    stage_x = np.tile(np.arange(T, dtype=np.float32)[:, None], (1, N))
    stage_y = np.zeros((T, N), dtype=np.float32)
    stage_z = np.zeros((T, N), dtype=np.float32)
    stage_h = np.zeros((T, N), dtype=np.float32)
    # Agent 1 removed at t=4 (<-9000); Agent 2 teleports >5000m at t=6; Agent 3 normal (+75m stays valid)
    stage_x[4:, 1] = -10000.0
    stage_x[6:, 2] += 6000.0
    stage_x[6:, 3] += 75.0

    dst_x = np.empty((N, R, T), dtype=np.float32)
    dst_y = np.empty((N, R, T), dtype=np.float32)
    dst_z = np.empty((N, R, T), dtype=np.float32)
    dst_h = np.empty((N, R, T), dtype=np.float32)
    dst_v = np.empty((N, R, T), dtype=np.bool_)
    binding.vec_wosac_commit_rollout(stage_x, stage_y, stage_z, stage_h, 0, dst_x, dst_y, dst_z, dst_h, dst_v, 2)
    assert np.array_equal(dst_x[:, 0, :], stage_x.T)
    assert np.all(dst_v[0, 0, :])
    assert np.all(dst_v[1, 0, :4]) and not np.any(dst_v[1, 0, 4:])
    assert np.all(dst_v[2, 0, :6]) and not np.any(dst_v[2, 0, 6:])
    assert np.all(dst_v[3, 0, :])

    # 3. collect_custom_policy_rollouts (obs=True vs obs=False, continuous actions)
    env = Drive(
        num_maps=10, map_ids=list(range(10)), split="testing",
        control_mode="control_wosac", init_mode="create_all_valid",
        init_steps=10, episode_length=91, action_type="continuous",
        goal_behavior=3, collision_behavior=0, offroad_behavior=0,
        max_controlled_agents=-1, num_agents=100, num_workers=2,
    )
    zero_act = np.zeros((env.num_agents, 2), dtype=np.float32)

    def pol_obs(step_idx, e, obs):
        assert obs is not None and obs.shape[0] == e.num_agents
        return zero_act

    pol_obs.requires_observations = True

    def pol_noobs(step_idx, e, obs):
        return zero_act

    pol_noobs.requires_observations = False

    gt_o, sim_o, val_o, _, _ = collect_custom_policy_rollouts(env, pol_obs, num_rollouts=2, sim_steps=20)
    gt_n, sim_n, val_n, _, _ = collect_custom_policy_rollouts(env, pol_noobs, num_rollouts=2, sim_steps=20)
    env.close()

    for k in ("x", "y", "z", "heading", "id"):
        assert np.array_equal(sim_o[k], sim_n[k]), f"sim[{k}] obs vs noobs mismatch"
    assert np.array_equal(val_o, val_n)


def test_wosac_fp64_disp_error_spatial_grid_and_fused_hist_parity():
    """Verify FP64 ADE precision, WosacSpatialGrid (nv > 128) 0-ULP parity, and fused hist reduce."""
    rng = np.random.default_rng(2026)

    # 1. FP64 displacement error precision on large-coordinate float64 & float32 trajectories
    N, R, T = 32, 8, 91
    base_coord = 1e6
    ref_x64 = base_coord + rng.normal(0.0, 5.0, (N, 1, T))
    ref_y64 = -base_coord + rng.normal(0.0, 5.0, (N, 1, T))
    sim_x64 = ref_x64 + rng.normal(0.0, 0.01, (N, R, T))
    sim_y64 = ref_y64 + rng.normal(0.0, 0.01, (N, R, T))
    ref_valid = rng.random((N, 1, T)) > 0.1
    ev_idx = torch.arange(N, dtype=torch.int64)

    # True FP64 reference
    disp64 = np.where(ref_valid, np.hypot(sim_x64 - ref_x64, sim_y64 - ref_y64), 0.0)
    vc = np.maximum(ref_valid.sum(axis=2, dtype=np.int64), 1)
    ade_r = disp64.sum(axis=2, dtype=np.float64) / vc
    ade_true = ade_r.mean(axis=-1)
    min_ade_true = ade_r.min(axis=1)

    ade_py, min_ade_py = wosac_metrics.compute_displacement_error(sim_x64, sim_y64, ref_x64, ref_y64, ref_valid)
    ade_cpp, min_ade_cpp = torch.ops.pufferlib.wosac_displacement_error_mt_cpu(
        torch.from_numpy(sim_x64), torch.from_numpy(sim_y64),
        torch.from_numpy(ref_x64), torch.from_numpy(ref_y64),
        torch.from_numpy(ref_valid), ev_idx, R, 4,
    )
    assert np.max(np.abs(ade_py - ade_true)) < 1e-15
    assert np.max(np.abs(min_ade_py - min_ade_true)) < 1e-15
    assert np.max(np.abs(ade_cpp.numpy() - ade_true)) < 1e-15
    assert np.max(np.abs(min_ade_cpp.numpy() - min_ade_true)) < 1e-15

    # 2. WosacSpatialGrid (N = 260 > 128) exact 0-ULP parity vs direct single-scenario CPU ops
    # Includes overlapping boxes, far outliers (>20 cells away), NaN agent, and identical TTC tie-break
    Ng, Rg, Tg = 260, 4, 15
    gx = rng.uniform(-120.0, 120.0, (Ng, Rg, Tg)).astype(np.float32)
    gy = rng.uniform(-120.0, 120.0, (Ng, Rg, Tg)).astype(np.float32)
    gh = rng.uniform(-np.pi, np.pi, (Ng, Rg, Tg)).astype(np.float32)
    # Place overlapping pair, far outlier (>500m), identical-distance TTC tie-break, and NaN slot
    gx[1] = gx[0] + 0.5
    gy[1] = gy[0] + 0.2
    gx[2] = 950.0
    gy[2] = -950.0
    gx[3, :, 5] = np.nan
    # Moving ego at index 4 with two leaders at identical distance ahead
    t_ax = np.arange(Tg, dtype=np.float32)
    gx[4] = t_ax[None, :] * 1.5
    gy[4] = 0.0
    gh[4] = 0.0
    gx[5] = gx[4] + 12.0
    gy[5] = 0.0
    gh[5] = 0.0
    gx[6] = gx[4] + 12.0
    gy[6] = 0.0
    gh[6] = 0.0

    glen = np.full(Ng, 4.5, dtype=np.float32)
    gwid = np.full(Ng, 2.0, dtype=np.float32)
    gv = np.ones((Ng, Rg, Tg), dtype=bool)
    gv[7, :, :] = False
    ref_v1 = np.ones((Ng, 1, Tg), dtype=bool)
    eval_indices = np.arange(0, 100, dtype=np.int64)
    E = eval_indices.size
    ev2res = np.full(Ng, -1, dtype=np.int64)
    ev2res[eval_indices] = np.arange(E, dtype=np.int64)

    sd_grid_1, coll_1, ttc_grid_1 = torch.ops.pufferlib.wosac_interaction_batch_cpu(
        torch.from_numpy(gx), torch.from_numpy(gy), torch.from_numpy(gh),
        torch.from_numpy(gv), torch.from_numpy(glen), torch.from_numpy(gwid),
        torch.arange(Ng, dtype=torch.int64), torch.tensor([0]), torch.tensor([Ng]),
        torch.from_numpy(ev2res), torch.from_numpy(ref_v1), E, Rg, 0.7, 0.1, 1,
    )
    sd_grid_8, coll_8, ttc_grid_8 = torch.ops.pufferlib.wosac_interaction_batch_cpu(
        torch.from_numpy(gx), torch.from_numpy(gy), torch.from_numpy(gh),
        torch.from_numpy(gv), torch.from_numpy(glen), torch.from_numpy(gwid),
        torch.arange(Ng, dtype=torch.int64), torch.tensor([0]), torch.tensor([Ng]),
        torch.from_numpy(ev2res), torch.from_numpy(ref_v1), E, Rg, 0.7, 0.1, 8,
    )
    # Compare against non-grid reference kernels directly
    sd_ref = torch.ops.pufferlib.wosac_distance_to_nearest_object_cpu(
        torch.from_numpy(gx), torch.from_numpy(gy),
        torch.from_numpy(np.broadcast_to(glen[:, None, None], (Ng, Rg, 1)).copy()),
        torch.from_numpy(np.broadcast_to(gwid[:, None, None], (Ng, Rg, 1)).copy()),
        torch.from_numpy(gh), torch.from_numpy(gv),
        torch.from_numpy(eval_indices), 0.7,
    )
    ttc_ref = torch.ops.pufferlib.wosac_time_to_collision_cpu(
        torch.from_numpy(gx), torch.from_numpy(gy),
        torch.from_numpy(np.broadcast_to(glen[:, None, None], (Ng, Rg, 1)).copy()),
        torch.from_numpy(np.broadcast_to(gwid[:, None, None], (Ng, Rg, 1)).copy()),
        torch.from_numpy(gh), torch.from_numpy(gv),
        torch.from_numpy(eval_indices), 0.1,
    )
    # 0-ULP bit-exact equality including NaNs and multi-thread timestep chunking
    assert np.array_equal(sd_grid_1.numpy(), sd_grid_8.numpy(), equal_nan=True)
    assert torch.equal(coll_1, coll_8)
    assert np.array_equal(ttc_grid_1.numpy(), ttc_grid_8.numpy(), equal_nan=True)
    assert np.array_equal(sd_grid_1.numpy(), sd_ref.numpy(), equal_nan=True)
    assert np.array_equal(ttc_grid_1.numpy(), ttc_ref.numpy(), equal_nan=True)

    # 3. Fused wosac_histogram_ll_reduce_mt_cpu parity (indep True/False, det/stoch, all-invalid NaN)
    A, R_eff, Th = 40, 32, 91
    log_v = rng.uniform(-5.0, 25.0, (A, 1, Th)).astype(np.float32)
    sim_v_stoch = rng.uniform(-5.0, 25.0, (A, R_eff, Th)).astype(np.float32)
    sim_v_det = sim_v_stoch[:, :1, :].copy()
    vmask = rng.random((A, Th)) > 0.15
    vmask[0, :] = False  # all-invalid row must produce NaN

    for sim_in in (sim_v_det, sim_v_stoch):
        for indep in (False, True):
            ts_ll = torch.ops.pufferlib.wosac_histogram_ll_timeseries_mt_cpu(
                torch.from_numpy(log_v), torch.from_numpy(sim_in), R_eff,
                0.0, 30.0, 100, 1e-3, indep, 4,
            ).numpy()
            ref_red = wosac_metrics._reduce_average_with_validity(ts_ll, vmask, axis=1)
            fused_1 = torch.ops.pufferlib.wosac_histogram_ll_reduce_mt_cpu(
                torch.from_numpy(log_v), torch.from_numpy(sim_in), torch.from_numpy(vmask),
                R_eff, 0.0, 30.0, 100, 1e-3, indep, 1,
            ).numpy()
            fused_4 = torch.ops.pufferlib.wosac_histogram_ll_reduce_mt_cpu(
                torch.from_numpy(log_v), torch.from_numpy(sim_in), torch.from_numpy(vmask),
                R_eff, 0.0, 30.0, 100, 1e-3, indep, 4,
            ).numpy()
            assert np.isnan(fused_1[0]) and np.isnan(ref_red[0])
            assert np.array_equal(fused_1[1:], fused_4[1:])
            assert np.allclose(fused_1[1:], ref_red[1:], atol=1e-13, rtol=1e-13)

    # 4. Single-scenario large batch (S=1, N=260) WOSACEvaluator auto vs 1w vs baseline
    gt_s1 = {
        "x": gx[:, :1, :].copy(),
        "y": gy[:, :1, :].copy(),
        "z": np.zeros((Ng, 1, Tg), dtype=np.float32),
        "heading": gh[:, :1, :].copy(),
        "valid": ref_v1.copy(),
        "id": np.where(np.arange(Ng) < 100, np.arange(Ng), -1).astype(np.int32)[:, None],
        "scenario_id": np.zeros((Ng, 1), dtype=np.int32),
        "is_vehicle": np.ones((Ng, 1), dtype=np.int32),
    }
    # Clear NaN in gt/sim for full WOSAC pipeline comparison
    gt_s1["x"][3] = 5.0
    gx_clean = gx.copy()
    gx_clean[3] = 5.0
    sim_s1 = {
        "x": gx_clean,
        "y": gy,
        "z": np.zeros((Ng, Rg, Tg), dtype=np.float32),
        "heading": gh,
        "id": np.broadcast_to(gt_s1["id"][..., None], (Ng, Rg, Tg)),
    }
    st_s1 = {"length": glen, "width": gwid}
    re_s1 = {
        "x": np.array([-150.0, 150.0, 150.0, -150.0], dtype=np.float32),
        "y": np.array([-150.0, -150.0, 150.0, 150.0], dtype=np.float32),
        "lengths": np.array([4], dtype=np.int64),
        "scenario_id": np.array([0], dtype=np.int32),
    }
    ev_auto = WOSACEvaluator({"eval": {"wosac_init_steps": 0, "wosac_num_rollouts": Rg, "num_workers": "auto"}, "train": {"device": "cpu"}})
    ev_1w = WOSACEvaluator({"eval": {"wosac_init_steps": 0, "wosac_num_rollouts": Rg, "num_workers": 1}, "train": {"device": "cpu"}})
    df_auto = ev_auto.compute_metrics(gt_s1, sim_s1, st_s1, re_s1, aggregate_results=False)
    df_1w = ev_1w.compute_metrics(gt_s1, sim_s1, st_s1, re_s1, aggregate_results=False)
    df_ref = ev_1w._compute_metrics_scene_df(gt_s1, sim_s1, st_s1, re_s1)
    assert ev_auto.resolved_num_workers == 1
    for col in df_auto.columns:
        assert np.array_equal(df_auto[col].to_numpy(), df_1w[col].to_numpy()), f"auto vs 1w diff in {col}"
        assert np.allclose(df_auto[col].to_numpy(), df_ref[col].to_numpy(), atol=1e-12, rtol=1e-12), f"fast vs ref diff in {col}"


def test_evaluator_zero_copy_custom_traffic_all_ego_positions(tmp_path: Path, monkeypatch):
    """Verify zero-copy slice(1, None)/slice(0, -1)/mask custom traffic parity for ego_a=0, mid, N-1."""
    data_root = _write_split(tmp_path, "testing", n_maps=3, n_agents=5)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(data_root))

    class _ConstEgo(BasePlanner):
        requires_observations = True

        def __init__(self, env, ac, other, ego_idx):
            lb, ub = ac.bounds
            super().__init__(1, 2, lb, ub)

        @property
        def population_size(self):
            return 1

        def plot(self, ax, state, axis_limits=None):
            pass

        def plan(self, current_step=0, obs=None, extract_trajectories=False):
            spd = float(obs[2]) if obs is not None else 0.0
            return np.array([0.1 - 0.01 * spd, 0.02], dtype=np.float32)

    class _ObsTraffic(BasePlanner):
        requires_observations = True

        def __init__(self, env, ac, ego_idx):
            lb, ub = ac.bounds
            super().__init__(1, 2, lb, ub)

        @property
        def population_size(self):
            return 1

        def plot(self, ax, state, axis_limits=None):
            pass

        def plan(self, current_step=0, obs=None, extract_trajectories=False):
            n = obs.shape[0]
            out = np.zeros((n, 2), dtype=np.float32)
            out[:, 0] = np.clip(0.2 - obs[:, 2], -1.0, 1.0)
            return out

    class _NoObsTraffic(BasePlanner):
        requires_observations = False

        def __init__(self, env, ac, ego_idx):
            lb, ub = ac.bounds
            super().__init__(1, 2, lb, ub)
            self.n_other = env.num_agents - 1

        @property
        def population_size(self):
            return 1

        def plot(self, ax, state, axis_limits=None):
            pass

        def plan(self, current_step=0, obs=None, extract_trajectories=False):
            assert obs is None
            return np.full((self.n_other, 2), 0.05, dtype=np.float32)

    class _BatchEgo(BatchPlanner):
        requires_observations = True
        requires_snapshots = False

        def plan_batch(self, current_step, active_mask, obs=None, snapshots=None):
            out = np.zeros((len(active_mask), 2), dtype=np.float32)
            out[:, 0] = 0.1 - 0.01 * obs[:, 2]
            out[:, 1] = 0.02
            return out

    # Test ego at index 0 (slice(1, None)), middle index 2 (bool mask), and last index 4 (slice(0, -1))
    ego_map = {0: 0, 1: 2, 2: 4}
    cfg_seq = EvaluatorConfig(
        split="testing", output_dir=str(tmp_path / "ct_seq"),
        episode_length=25, goal_behavior=1, batch_size=1, num_workers=1,
    )
    cfg_wf = EvaluatorConfig(
        split="testing", output_dir=str(tmp_path / "ct_wf"),
        episode_length=25, goal_behavior=1, batch_size=3, num_workers=1,
    )
    cfg_rb = EvaluatorConfig(
        split="testing", output_dir=str(tmp_path / "ct_rb"),
        episode_length=25, goal_behavior=1, batch_size=3, num_workers=1,
    )
    ev_seq = Evaluator(cfg_seq, _ConstEgo, _ObsTraffic)
    ev_wf = Evaluator(cfg_wf, _ConstEgo, _ObsTraffic)
    ev_rb = Evaluator(cfg_rb, _ConstEgo, _ObsTraffic)
    ev_seq.run([0, 1, 2], ego_agent_indices=ego_map)
    ev_wf.run([0, 1, 2], ego_agent_indices=ego_map)
    ev_rb.run_batched([0, 1, 2], _BatchEgo(), ego_agent_indices=ego_map)

    for m_s, m_w, m_b in zip(ev_seq.all_metrics, ev_wf.all_metrics, ev_rb.all_metrics):
        assert m_s.map_id == m_w.map_id == m_b.map_id
        assert m_s.num_steps == m_w.num_steps == m_b.num_steps
        assert np.isclose(m_s.total_reward, m_w.total_reward, atol=1e-6)
        assert np.isclose(m_s.total_reward, m_b.total_reward, atol=1e-6)

    # Also verify custom traffic with requires_observations=False skips non-ego obs cleanly
    cfg_noobs = EvaluatorConfig(
        split="testing", output_dir=str(tmp_path / "ct_noobs"),
        episode_length=25, goal_behavior=1, batch_size=3, num_workers=1,
    )
    ev_noobs = Evaluator(cfg_noobs, _ConstEgo, _NoObsTraffic)
    ev_noobs.run([0, 1, 2], ego_agent_indices=ego_map)
    assert len(ev_noobs.all_metrics) == 3


def test_wosac_spatial_grid_dense_pileup_and_edge_cases():
    """Verify WosacSpatialGrid dense-cell deduplication, ring-0 NaN-heading, and negative-ehl TTC parity."""
    rng = np.random.default_rng(1234)
    Ng, Rg, Tg = 350, 2, 8

    # 1. Dense pileup cell: 240 agents at (-10000, -10000, 0.0) across 6 distinct sizes +
    #    10 unique nearby agents in the same cell + 100 normal driving agents
    gx = rng.uniform(-80.0, 80.0, (Ng, Rg, Tg)).astype(np.float32)
    gy = rng.uniform(-80.0, 80.0, (Ng, Rg, Tg)).astype(np.float32)
    gh = rng.uniform(-np.pi, np.pi, (Ng, Rg, Tg)).astype(np.float32)
    glen = rng.choice(np.array([4.2, 4.5, 4.8, 5.1, 2.0, 6.5], dtype=np.float32), size=Ng)
    gwid = rng.choice(np.array([1.8, 2.0, 2.2], dtype=np.float32), size=Ng)

    # Pileup 240 agents at (-10000, -10000)
    gx[:240] = -10000.0
    gy[:240] = -10000.0
    gh[:240] = 0.0
    # Add 10 distinct positions inside the same (-10000, -10000) cell (including 1 singleton size)
    for j in range(10):
        idx = 240 + j
        gx[idx] = -10000.0 + 0.5 * (j + 1)
        gy[idx] = -10000.0 + 0.3 * j
        gh[idx] = 0.1 * j
    glen[240] = 7.77
    gwid[240] = 2.77

    # Also test ring-0 NaN heading at 10m with closer valid neighbor at 2m (ego=260)
    gx[260] = 1.0
    gy[260] = 1.0
    gh[260] = 0.0
    gx[261] = 3.0
    gy[261] = 1.0
    gh[261] = 0.0
    gx[349] = 11.0
    gy[349] = 1.0
    gh[349, :, 3] = np.nan

    gv = np.ones((Ng, Rg, Tg), dtype=bool)
    ref_v1 = np.ones((Ng, 1, Tg), dtype=bool)
    eval_indices = np.concatenate([np.arange(0, 20), np.arange(240, 270)]).astype(np.int64)
    E = eval_indices.size
    ev2res = np.full(Ng, -1, dtype=np.int64)
    ev2res[eval_indices] = np.arange(E, dtype=np.int64)

    sd_1, coll_1, ttc_1 = torch.ops.pufferlib.wosac_interaction_batch_cpu(
        torch.from_numpy(gx), torch.from_numpy(gy), torch.from_numpy(gh),
        torch.from_numpy(gv), torch.from_numpy(glen), torch.from_numpy(gwid),
        torch.arange(Ng, dtype=torch.int64), torch.tensor([0]), torch.tensor([Ng]),
        torch.from_numpy(ev2res), torch.from_numpy(ref_v1), E, Rg, 0.7, 0.1, 1,
    )
    sd_4, coll_4, ttc_4 = torch.ops.pufferlib.wosac_interaction_batch_cpu(
        torch.from_numpy(gx), torch.from_numpy(gy), torch.from_numpy(gh),
        torch.from_numpy(gv), torch.from_numpy(glen), torch.from_numpy(gwid),
        torch.arange(Ng, dtype=torch.int64), torch.tensor([0]), torch.tensor([Ng]),
        torch.from_numpy(ev2res), torch.from_numpy(ref_v1), E, Rg, 0.7, 0.1, 4,
    )
    sd_ref = torch.ops.pufferlib.wosac_distance_to_nearest_object_cpu(
        torch.from_numpy(gx), torch.from_numpy(gy),
        torch.from_numpy(np.broadcast_to(glen[:, None, None], (Ng, Rg, 1)).copy()),
        torch.from_numpy(np.broadcast_to(gwid[:, None, None], (Ng, Rg, 1)).copy()),
        torch.from_numpy(gh), torch.from_numpy(gv),
        torch.from_numpy(eval_indices), 0.7,
    )
    ttc_ref = torch.ops.pufferlib.wosac_time_to_collision_cpu(
        torch.from_numpy(gx), torch.from_numpy(gy),
        torch.from_numpy(np.broadcast_to(glen[:, None, None], (Ng, Rg, 1)).copy()),
        torch.from_numpy(np.broadcast_to(gwid[:, None, None], (Ng, Rg, 1)).copy()),
        torch.from_numpy(gh), torch.from_numpy(gv),
        torch.from_numpy(eval_indices), 0.1,
    )
    assert np.array_equal(sd_1.numpy(), sd_4.numpy(), equal_nan=True)
    assert torch.equal(coll_1, coll_4)
    assert np.array_equal(ttc_1.numpy(), ttc_4.numpy(), equal_nan=True)
    assert np.array_equal(sd_1.numpy(), sd_ref.numpy(), equal_nan=True)
    assert np.array_equal(ttc_1.numpy(), ttc_ref.numpy(), equal_nan=True)

    # 2. Negative ehl leader in cell -1 (TTC fallback parity)
    t_ax = np.arange(Tg, dtype=np.float32)
    gx_n = np.full((Ng, 1, Tg), 500.0, dtype=np.float32)
    gy_n = np.full((Ng, 1, Tg), 500.0, dtype=np.float32)
    gh_n = np.zeros((Ng, 1, Tg), dtype=np.float32)
    gx_n[0, 0, :] = 0.1 + t_ax * 1.0
    gy_n[0, 0, :] = 0.0
    gx_n[1, 0, :] = -10.0 + t_ax * 0.5
    gy_n[1, 0, :] = 0.0
    glen_n = np.full(Ng, 0.2, dtype=np.float32)
    glen_n[0] = -40.0
    ev0 = np.array([0], dtype=np.int64)
    ev2r0 = np.full(Ng, -1, dtype=np.int64)
    ev2r0[0] = 0
    _, _, ttc_ng = torch.ops.pufferlib.wosac_interaction_batch_cpu(
        torch.from_numpy(gx_n), torch.from_numpy(gy_n), torch.from_numpy(gh_n),
        torch.ones((Ng, 1, Tg), dtype=torch.bool), torch.from_numpy(glen_n), torch.from_numpy(gwid),
        torch.arange(Ng, dtype=torch.int64), torch.tensor([0]), torch.tensor([Ng]),
        torch.from_numpy(ev2r0), torch.ones((Ng, 1, Tg), dtype=torch.bool), 1, 1, 0.7, 0.1, 1,
    )
    ttc_nr = torch.ops.pufferlib.wosac_time_to_collision_cpu(
        torch.from_numpy(gx_n), torch.from_numpy(gy_n),
        torch.from_numpy(np.broadcast_to(glen_n[:, None, None], (Ng, 1, 1)).copy()),
        torch.from_numpy(np.broadcast_to(gwid[:, None, None], (Ng, 1, 1)).copy()),
        torch.from_numpy(gh_n), torch.ones((Ng, 1, Tg), dtype=torch.bool),
        torch.from_numpy(ev0), 0.1,
    )
    assert np.array_equal(ttc_ng.numpy(), ttc_nr.numpy(), equal_nan=True)


def test_wosac_fused_step_default_rf_broadcast_and_skip_metrics_guard(tmp_path: Path, monkeypatch):
    """Verify fused WOSAC step works with default resample_frequency=91, broadcast actions, and skip_metrics guard."""
    data_root = _write_split(tmp_path, "testing", n_maps=4, n_agents=6)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(data_root))

    # 1. Default resample_frequency=91 with broadcastable (1, 2) and (2,) actions vs explicit env.step
    env = Drive(
        num_maps=4, map_ids=[0, 1, 2, 3], split="testing",
        control_mode="control_wosac", init_mode="create_all_valid",
        init_steps=10, episode_length=91, action_type="continuous",
        goal_behavior=3, collision_behavior=0, offroad_behavior=0,
        max_controlled_agents=-1, num_workers=2,
    )
    assert env.resample_frequency == 91
    full_act = np.tile(np.array([[0.15, -0.05]], dtype=np.float32), (env.num_agents, 1))

    def pol_full(s, e, o):
        return full_act

    pol_full.requires_observations = False

    def pol_bcast(s, e, o):
        return np.array([[0.15, -0.05]], dtype=np.float32)

    pol_bcast.requires_observations = False

    _, sim_f, val_f, _, _ = collect_custom_policy_rollouts(env, pol_full, num_rollouts=2, sim_steps=20)
    _, sim_b, val_b, _, _ = collect_custom_policy_rollouts(env, pol_bcast, num_rollouts=2, sim_steps=20)
    for k in ("x", "y", "z", "heading", "id"):
        assert np.array_equal(sim_f[k], sim_b[k]), f"broadcast action mismatch on {k}"
    assert np.array_equal(val_f, val_b)

    # Verify mismatched discrete action passed to continuous env raises ValueError
    st_buf = np.empty((5, env.num_agents), dtype=np.float32)
    with pytest.raises(ValueError, match="Discrete"):
        binding.vec_wosac_record_and_step(
            env.c_envs, np.zeros(env.num_agents, dtype=np.int32), 0,
            st_buf, st_buf, st_buf, st_buf, None,
        )
    env.close()

    # 2. Verify drive.h skip_metrics=1 with collision_behavior=1 does NOT corrupt reward_components / reward_comfort
    def _run_rewards(skip_m: int):
        e = Drive(
            num_maps=2, map_ids=[0, 1], split="testing",
            control_mode="control_evaluation", init_mode="create_all_valid",
            episode_length=30, action_type="continuous",
            collision_behavior=1, offroad_behavior=1, reward_comfort=0.1, num_workers=1,
        )
        e.reset()
        binding.vec_set_skip_metrics(e.c_envs, skip_m)
        act = np.full((e.num_agents, 2), 0.2, dtype=np.float32)
        rews, rcs = [], []
        for _ in range(10):
            _, r, _, _, _ = e.step(act)
            rews.append(r.copy())
            rcs.append(e.reward_components.copy())
        e.close()
        return rews, rcs

    r0, rc0 = _run_rewards(0)
    r1, rc1 = _run_rewards(1)
    for a, b in zip(r0, r1):
        assert np.array_equal(a, b)
    for a, b in zip(rc0, rc1):
        assert np.array_equal(a, b)


def test_smart_wavefront_error_isolation_long_episode_and_cpp_checks(tmp_path: Path, monkeypatch):
    """Verify _WavefrontSMARTAdapter step>0 error isolation, >200 step buffer growth, and C++ TORCH_CHECKs."""
    data_root = _write_split(tmp_path, "testing", n_maps=4, n_agents=6)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(data_root))

    mcb = load_map_codebook()
    mot = load_motion_codebook()
    ac = ActionConfig()
    ac_lb, ac_ub = ac.bounds
    scfg = SMARTConfig(device="cpu", greedy=True, repredict_interval=5)
    traffic_cfg = {"eval": {"episode_length": 15}, "traffic": {"type": "idm", "idm": {"target_velocity": 15.0}}}
    other_fac = functools.partial(create_traffic_controller, traffic_cfg)

    # 1. Fail ONLY slot 1 (2nd single-graph retry) on step >= 5 -> other 3 maps must succeed!
    class _Map1Step5FailModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))
            self.batched_calls = 0
            self.single_retry_idx = 0

        def inference(self, data, greedy=True, temperature=1.0, max_steps=80):
            if getattr(data, "num_graphs", 1) > 1:
                self.batched_calls += 1
                if self.batched_calls == 2:
                    raise RuntimeError("batched fail at step 5")
            else:
                self.single_retry_idx += 1
                if self.single_retry_idx == 2:
                    raise RuntimeError("slot-1 specific fail at step 5")
            n = int(data["agent"]["position"].shape[0])
            return {"pred_traj": torch.zeros(n, 80, 2), "pred_head": torch.zeros(n, 80)}

    m_iso = _Map1Step5FailModel()

    def _ego_fac(env, action_config, other_planner, ego_idx):
        return SMARTPlanner(
            env, ego_idx, ac_lb, ac_ub, scfg, model=m_iso,
            motion_codebook_data=mot, map_codebook=mcb,
        )

    cfg = EvaluatorConfig(
        split="testing", output_dir=str(tmp_path / "iso_wf"),
        episode_length=12, goal_behavior=1, batch_size=4, num_workers=1,
    )
    ev = Evaluator(cfg, _ego_fac, other_fac)
    ev.run([0, 1, 2, 3])
    # Must NOT crash Evaluator.run(); the 3 healthy maps complete while slot 1 is isolated!
    assert len(ev.all_metrics) == 3
    assert sorted(m.map_id for m in ev.all_metrics) == [0, 2, 3]

    # 2. Dynamic flat history buffer growth past initial max_steps=200
    dm = _ZeroSmartModel()
    env = Drive(
        num_maps=2, map_ids=[0, 1], split="testing",
        control_mode="control_wosac", init_mode="create_all_valid",
        init_steps=10, episode_length=91, action_type="continuous",
        goal_behavior=3, collision_behavior=0, offroad_behavior=0,
        max_controlled_agents=-1, num_workers=1,
    )
    obs, _ = env.reset()
    planners = [
        SMARTPlanner(env, 0, ac_lb, ac_ub, scfg, model=dm, motion_codebook_data=mot, map_codebook=mcb, map_env_index=i)
        for i in range(2)
    ]
    ctrl = BatchSMARTController(planners, dm, torch.device("cpu"), greedy=True, inference_chunk_size=2)
    ctrl._flat_max_steps = 16  # Force dynamic growth after just a few steps
    ctrl.reset()
    for s in range(12):
        acts = ctrl.step(s, env, obs)
        assert acts.shape == (env.num_agents, 2)
        obs, _, _, _, _ = env.step(acts)
    assert ctrl._flat_max_steps > 16
    assert ctrl._flat_num_steps == 11 + 12
    env.close()

    # 3. C++ SMART closed-loop op TORCH_CHECK guards reject malformed inputs cleanly
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.smart_build_closed_loop_stage1_cpu(
            torch.zeros(2, 11, 3),  # wrong last dim (must be 2)
            torch.zeros(2, 11), torch.zeros(2, 11, 2), torch.ones(2, 11, dtype=torch.bool),
            torch.ones(2), torch.ones(2), torch.ones(2, dtype=torch.int32),
            torch.tensor([0, 2]), torch.tensor([0]), 11, 80, 5, 1,
        )
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.smart_build_closed_loop_finalize_cpu(
            torch.zeros(2, 18, 2, dtype=torch.float64),  # wrong dtype (must be float32)
            torch.zeros(2, 18), torch.zeros(2, 2, 2), torch.zeros(2, 2),
            torch.zeros(2, 2, 2), torch.zeros(2, 2), torch.zeros(2, 2), 2.0, 1,
        )
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.smart_center_map_batch_cpu(
            torch.zeros(4, 2),  # wrong last dim (must be 3)
            torch.zeros(4, 3, 2), torch.tensor([0, 4]), torch.zeros(1, 2), 1,
        )


def test_r2_sim_id_writable_and_torch_no_warning(tmp_path: Path, monkeypatch):
    """Verify sim['id'] is writable, C-contiguous, isolated, and warning-free in torch.from_numpy."""
    import warnings
    from pufferlib.ocean.benchmark.eval_realism import _evaluate_open_loop

    data_root = _write_split(tmp_path, "testing", n_maps=4, n_agents=6)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(data_root))

    env = Drive(
        num_maps=4, map_ids=[0, 1, 2, 3], split="testing",
        control_mode="control_wosac", init_mode="create_all_valid",
        init_steps=10, episode_length=91, action_type="continuous",
        goal_behavior=3, collision_behavior=0, offroad_behavior=0,
        max_controlled_agents=-1, num_workers=2,
    )

    def zero_pol(step, e, obs):
        return np.zeros((e.num_agents, 2), dtype=np.float32)

    zero_pol.requires_observations = False

    gt_c, sim_c, _, _, _ = collect_custom_policy_rollouts(env, zero_pol, num_rollouts=3, sim_steps=20)
    assert sim_c["id"].flags.writeable and sim_c["id"].flags.c_contiguous
    assert sim_c["id"].dtype == np.int32
    assert sim_c["id"].shape == (env.num_agents, 3, 20)
    assert np.array_equal(sim_c["id"], np.broadcast_to(gt_c["id"][:, :1, None], (env.num_agents, 3, 20)))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t_id = torch.from_numpy(sim_c["id"])
    assert not caught, f"Unexpected warnings from torch.from_numpy(sim['id']): {[str(w.message) for w in caught]}"
    assert int(t_id[0, 0, 0]) == int(gt_c["id"][0, 0])

    # In-place mutation must not alias other rollouts/timesteps or gt["id"]
    orig_val = int(sim_c["id"][0, 0, 0])
    sim_c["id"][0, 0, 0] = orig_val + 77
    assert int(sim_c["id"][0, 1, 0]) == orig_val
    assert int(sim_c["id"][0, 0, 1]) == orig_val
    assert int(gt_c["id"][0, 0]) == orig_val

    # WOSACEvaluator.collect_simulated_trajectories (fused-step path)
    class _DummyPPOPolicy(torch.nn.Module):
        def forward_eval(self, obs_t, state=None):
            n = obs_t.shape[0]
            return torch.distributions.Normal(torch.zeros(n, 2), torch.full((n, 2), 1e-4)), torch.zeros(n)

    w_eval = WOSACEvaluator({"device": "cpu"})
    w_eval.num_rollouts = 2
    w_eval.sim_steps = 15
    traj_fused = w_eval.collect_simulated_trajectories(
        {"train": {"device": "cpu", "use_rnn": False}}, env, _DummyPPOPolicy()
    )
    assert traj_fused["id"].flags.writeable and traj_fused["id"].flags.c_contiguous
    with warnings.catch_warnings(record=True) as caught2:
        warnings.simplefilter("always")
        _ = torch.from_numpy(traj_fused["id"])
    assert not caught2

    # Direct vec_wosac_fill_id edge cases: N=0, odd T sizes (1, 7, 15, 17, 91), and >=32MiB NT path
    for n_a, r_a, t_a in ((0, 2, 10), (3, 1, 1), (5, 3, 7), (7, 2, 15), (9, 2, 17), (12, 4, 91)):
        src = np.arange(100, 100 + n_a, dtype=np.int32)
        out = np.empty((n_a, r_a, t_a), dtype=np.int32)
        binding.vec_wosac_fill_id(src, out, 2)
        expected = np.broadcast_to(src[:, None, None], (n_a, r_a, t_a))
        assert np.array_equal(out, expected)

    # Large >= 32 MiB buffer exercising AVX-512/AVX2 streaming store path
    src_big = np.arange(1, 1 + 4096, dtype=np.int32)
    out_big = np.empty((4096, 32, 70), dtype=np.int32)  # ~36.7 MiB
    binding.vec_wosac_fill_id(src_big, out_big, 4)
    assert np.array_equal(out_big[:, 0, 0], src_big)
    assert np.array_equal(out_big[:, 31, 69], src_big)
    assert np.array_equal(out_big[1234, :, :], np.full((32, 70), src_big[1234], dtype=np.int32))

    # Open-loop sim["id"]
    class _ParamFreeModel:
        def inference(self, data, greedy=False, temperature=1.0, max_steps=80):
            n = int(data["agent"]["position"].shape[0])
            return {"pred_traj": torch.zeros(n, 80, 2), "pred_head": torch.zeros(n, 80)}

    gt_ol, sim_ol, _, _, _ = _evaluate_open_loop(
        env, "smart", {"greedy": True, "batch_size": 2}, None, 2, 25, 91, _ParamFreeModel(), None
    )
    assert sim_ol["id"].flags.writeable and sim_ol["id"].flags.c_contiguous
    assert np.array_equal(sim_ol["id"], np.broadcast_to(gt_ol["id"][:, :1, None], (env.num_agents, 2, 25)))
    with warnings.catch_warnings(record=True) as caught3:
        warnings.simplefilter("always")
        _ = torch.from_numpy(sim_ol["id"])
    assert not caught3
    env.close()


def test_r2_lazy_list_numpy_array_protocol_and_collision_classifier(tmp_path: Path, monkeypatch):
    """Verify BbxFloatList/BbxIntList C __array__ fast path, copy=False error, and classifier parity."""
    from pufferlib.evaluation.collision_classifier import ego_crossed_lane_divider, _nearest_lane_heading

    data_root = _write_split(tmp_path, "testing", n_maps=2, n_agents=6)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(data_root))

    env = Drive(
        num_maps=1, map_ids=[0], split="testing",
        control_mode="control_evaluation", init_mode="create_all_valid",
        episode_length=30, action_type="continuous", num_workers=1,
    )
    env.reset()
    st = env.get_state()[0]
    entities = st["entities"]
    ag0 = entities[0]
    tx = ag0["traj_x"]
    tv = ag0["traj_valid"]

    # Unmaterialized C __array__ fast path vs materialized list()
    arr_f64 = np.asarray(tx, dtype=np.float64)
    arr_f32 = np.asarray(tx, dtype=np.float32)
    arr_def = np.asarray(tx)
    arr_i64 = np.asarray(tv)
    arr_i32 = np.asarray(tv, dtype=np.int32)
    assert arr_def.dtype == np.float64
    assert arr_i64.dtype == np.int64
    assert arr_f32.dtype == np.float32
    assert arr_i32.dtype == np.int32

    # copy=False must raise ValueError per NumPy 2.0 __array__ protocol
    with pytest.raises(ValueError):
        np.array(tx, copy=False)
    with pytest.raises(ValueError):
        np.array(tv, copy=False)

    # Materialize and verify 0-ULP parity
    ref_x = np.array(list(tx), dtype=np.float64)
    ref_v = np.array(list(tv), dtype=np.int64)
    assert np.array_equal(arr_f64, ref_x)
    assert np.array_equal(arr_def, ref_x)
    assert np.array_equal(arr_f32, ref_x.astype(np.float32))
    assert np.array_equal(arr_i64, ref_v)
    assert np.array_equal(arr_i32, ref_v.astype(np.int32))
    # Post-materialization __array__ must also match
    assert np.array_equal(np.asarray(tx, dtype=np.float64), ref_x)
    assert np.array_equal(np.asarray(tv, dtype=np.int64), ref_v)

    # Classifier parity between lazy state and plain-Python deep copy
    st_fresh = env.get_state()[0]
    plain_entities = [
        {k: (list(v) if isinstance(v, list) else v) for k, v in e.items()}
        for e in st_fresh["entities"]
    ]
    ego_e = plain_entities[0]
    pts = [(ego_e["x"], ego_e["y"]), (ego_e["x"] + 0.5, ego_e["y"])]
    assert ego_crossed_lane_divider(pts, ego_e["width"], st_fresh["entities"]) == ego_crossed_lane_divider(
        pts, ego_e["width"], plain_entities
    )
    h_lazy = _nearest_lane_heading(ego_e["x"], ego_e["y"], st_fresh["entities"])
    h_plain = _nearest_lane_heading(ego_e["x"], ego_e["y"], plain_entities)
    assert h_lazy == h_plain
    env.close()


def test_r2_obs_avx512_stream_and_extended_skip_metrics_parity(tmp_path: Path, monkeypatch):
    """Verify 0-ULP obs parity for AVX-512 + streaming stores and extended skip_metrics=2."""
    data_root = _write_split(tmp_path, "testing", n_maps=4, n_agents=40)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(data_root))

    # 1. Extended skip_metrics=2 with collision_behavior=1/2 and offroad_behavior=1/2 vs skip_metrics=0
    for coll_b, offr_b, goal_b in ((1, 1, 2), (2, 2, 3), (2, 0, 4)):
        def _run_sim(skip_m: int):
            e = Drive(
                num_maps=4, map_ids=[0, 1, 2, 3], split="testing",
                control_mode="control_wosac", init_mode="create_all_valid",
                init_steps=10, episode_length=91, action_type="continuous",
                goal_behavior=goal_b, collision_behavior=coll_b, offroad_behavior=offr_b,
                max_controlled_agents=-1, num_workers=2,
            )
            if skip_m:
                binding.vec_set_skip_metrics(e.c_envs, skip_m)
            obs0, _ = e.reset()
            obs_hist = [obs0.copy()]
            act = np.tile(np.array([[0.35, 0.25]], dtype=np.float32), (e.num_agents, 1))
            for _ in range(15):
                ob, _, _, _, _ = e.step(act)
                obs_hist.append(ob.copy())
            st = e.get_global_agent_state()
            e.close()
            return obs_hist, st

        obs_ref, st_ref = _run_sim(0)
        obs_fast, st_fast = _run_sim(2)
        for s_idx, (o0, o2) in enumerate(zip(obs_ref, obs_fast)):
            assert np.array_equal(o0, o2), f"obs mismatch at step {s_idx} for cb={coll_b}, ob={offr_b}, gb={goal_b}"
        for k in ("x", "y", "z", "heading"):
            assert np.array_equal(st_ref[k], st_fast[k]), f"state {k} mismatch for cb={coll_b}, ob={offr_b}"

    # 2. Verify streaming stores (>= 32 MiB obs buffer) vs regular stores (small obs buffer) 0-ULP parity
    # Use 200 copies of maps 0..3 with 40 agents each -> 8000 * 1151 * 4 = 36.8 MiB (> 32 MiB threshold!)
    big_map_ids = [i % 4 for i in range(200)]
    env_small = Drive(
        num_maps=4, map_ids=[0, 1, 2, 3], split="testing",
        control_mode="control_wosac", init_mode="create_all_valid",
        init_steps=10, episode_length=91, action_type="continuous",
        goal_behavior=3, collision_behavior=0, offroad_behavior=0,
        max_controlled_agents=-1, num_workers=2,
    )
    env_big = Drive(
        num_maps=200, map_ids=big_map_ids, split="testing",
        control_mode="control_wosac", init_mode="create_all_valid",
        init_steps=10, episode_length=91, action_type="continuous",
        goal_behavior=3, collision_behavior=0, offroad_behavior=0,
        max_controlled_agents=-1, num_workers=4,
    )
    assert env_big.observations.nbytes >= 32 * 1024 * 1024
    obs_s0, _ = env_small.reset()
    obs_b0, _ = env_big.reset()
    n4 = env_small.num_agents
    assert np.array_equal(obs_s0, obs_b0[:n4])
    assert np.array_equal(obs_s0, obs_b0[n4 : 2 * n4])
    act_s = np.tile(np.array([[0.2, -0.1]], dtype=np.float32), (n4, 1))
    act_b = np.tile(np.array([[0.2, -0.1]], dtype=np.float32), (env_big.num_agents, 1))
    for _ in range(5):
        os_i, _, _, _, _ = env_small.step(act_s)
        ob_i, _, _, _, _ = env_big.step(act_b)
        assert np.array_equal(os_i, ob_i[:n4])
        assert np.array_equal(os_i, ob_i[-n4:])
    env_small.close()
    env_big.close()


def test_r2_cpp_pool_fork_exception_parallel_bvh_and_dense_simd_parity():
    """Verify persistent C++ pool fork safety, exception recovery, parallel SegBvh, and dense SIMD grid."""
    import os

    rng = np.random.default_rng(2026)

    # 1. Parallel SegBvh (S=1 with > 8192 road segments, nw=8 vs nw=1) 0-ULP parity
    n_polys = 1000
    pts_per_poly = 12  # 11,000 segments (> 8192 parallel threshold)
    px_list, py_list = [], []
    for i in range(n_polys):
        bx = float((i % 50) * 10.0)
        by = float((i // 50) * 10.0)
        t_v = np.linspace(0.0, 9.0, pts_per_poly, dtype=np.float32)
        px_list.append(bx + t_v)
        py_list.append(by + np.sin(t_v + i) * 0.5)
    poly_x = np.concatenate(px_list).astype(np.float32)
    poly_y = np.concatenate(py_list).astype(np.float32)
    poly_lens = np.full(n_polys, pts_per_poly, dtype=np.int64)
    poly_offs = np.arange(n_polys, dtype=np.int64) * pts_per_poly
    poly_ord = np.arange(n_polys, dtype=np.int64)

    E = 32
    R, T = 2, 10
    sx = rng.uniform(0.0, 490.0, size=(E, R, T)).astype(np.float32)
    sy = rng.uniform(0.0, 190.0, size=(E, R, T)).astype(np.float32)
    sh = rng.uniform(-np.pi, np.pi, size=(E, R, T)).astype(np.float32)
    rx = sx[:, :1, :].copy()
    ry = sy[:, :1, :].copy()
    rh = sh[:, :1, :].copy()
    rv = np.ones((E, 1, T), dtype=bool)
    ln = np.full(E, 4.5, dtype=np.float32)
    wd = np.full(E, 2.0, dtype=np.float32)
    ev_idx = np.arange(E, dtype=np.int64)

    args_common = (
        torch.from_numpy(sx), torch.from_numpy(sy), torch.from_numpy(sh),
        torch.from_numpy(rx), torch.from_numpy(ry), torch.from_numpy(rh),
        torch.from_numpy(rv), torch.from_numpy(ln), torch.from_numpy(wd),
        torch.from_numpy(ev_idx), torch.from_numpy(ev_idx),
        torch.tensor([0], dtype=torch.int64), torch.tensor([E], dtype=torch.int64),
        torch.from_numpy(poly_x), torch.from_numpy(poly_y),
        torch.from_numpy(poly_lens), torch.from_numpy(poly_offs),
        torch.from_numpy(poly_ord),
        torch.tensor([0], dtype=torch.int64), torch.tensor([n_polys], dtype=torch.int64),
        R, 0.01, 0.0,
    )
    res_1 = torch.ops.pufferlib.wosac_map_batch_cpu(*args_common, 1)
    res_8 = torch.ops.pufferlib.wosac_map_batch_cpu(*args_common, 8)
    for a, b in zip(res_1, res_8):
        assert np.array_equal(a.numpy(), b.numpy(), equal_nan=True)

    # 2. Dense-cell AVX-512/AVX2 SIMD parity (nv=240 all packed inside 16m cell: unique + dup + NaN)
    N_d = 240
    R_d, T_d = 2, 6
    cx_d = rng.uniform(0.0, 12.0, size=(N_d, R_d, T_d)).astype(np.float32)
    cy_d = rng.uniform(0.0, 12.0, size=(N_d, R_d, T_d)).astype(np.float32)
    h_d = rng.uniform(-0.5, 0.5, size=(N_d, R_d, T_d)).astype(np.float32)
    # Inject exact duplicates + NaN
    cx_d[200:220] = cx_d[0]
    cy_d[200:220] = cy_d[0]
    h_d[200:220] = h_d[0]
    cx_d[235, 0, 3] = np.nan
    len_d = np.full(N_d, 4.5, dtype=np.float32)
    wid_d = np.full(N_d, 2.0, dtype=np.float32)
    val_d = np.ones((N_d, R_d, T_d), dtype=bool)
    ev_d = np.arange(0, N_d, 10, dtype=np.int64)
    ev2r = np.full(N_d, -1, dtype=np.int64)
    for i, e in enumerate(ev_d):
        ev2r[e] = i

    sd_g, coll_g, ttc_g = torch.ops.pufferlib.wosac_interaction_batch_cpu(
        torch.from_numpy(cx_d), torch.from_numpy(cy_d), torch.from_numpy(h_d),
        torch.from_numpy(val_d), torch.from_numpy(len_d), torch.from_numpy(wid_d),
        torch.arange(N_d, dtype=torch.int64), torch.tensor([0]), torch.tensor([N_d]),
        torch.from_numpy(ev2r), torch.ones((N_d, 1, T_d), dtype=torch.bool),
        len(ev_d), R_d, 0.7, 0.1, 4,
    )
    sd_ref = torch.ops.pufferlib.wosac_distance_to_nearest_object_cpu(
        torch.from_numpy(cx_d), torch.from_numpy(cy_d),
        torch.from_numpy(np.broadcast_to(len_d[:, None, None], (N_d, R_d, 1)).copy()),
        torch.from_numpy(np.broadcast_to(wid_d[:, None, None], (N_d, R_d, 1)).copy()),
        torch.from_numpy(h_d), torch.from_numpy(val_d), torch.from_numpy(ev_d), 0.7,
    )
    ttc_ref = torch.ops.pufferlib.wosac_time_to_collision_cpu(
        torch.from_numpy(cx_d), torch.from_numpy(cy_d),
        torch.from_numpy(np.broadcast_to(len_d[:, None, None], (N_d, R_d, 1)).copy()),
        torch.from_numpy(np.broadcast_to(wid_d[:, None, None], (N_d, R_d, 1)).copy()),
        torch.from_numpy(h_d), torch.from_numpy(val_d), torch.from_numpy(ev_d), 0.1,
    )
    assert np.array_equal(sd_g.numpy(), sd_ref.numpy(), equal_nan=True)
    assert np.array_equal(ttc_g.numpy(), ttc_ref.numpy(), equal_nan=True)

    # 3. Pool exception recovery & os.fork() child safety
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.wosac_zero_f32_mt_cpu(torch.zeros(10, dtype=torch.int64), 4)
    z_ok = torch.ones(4096, dtype=torch.float32)
    torch.ops.pufferlib.wosac_zero_f32_mt_cpu(z_ok, 4)
    assert float(z_ok.abs().max()) == 0.0

    pid = os.fork()
    if pid == 0:
        try:
            z_child = torch.ones(8192, dtype=torch.float32)
            torch.ops.pufferlib.wosac_zero_f32_mt_cpu(z_child, 4)
            ok = (float(z_child.abs().max()) == 0.0)
            os._exit(0 if ok else 2)
        except Exception:
            os._exit(3)
    else:
        _, status = os.waitpid(pid, 0)
        assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0


def test_r2_smart_fused_builder_batch_clone_and_open_loop_edge_cases(tmp_path: Path, monkeypatch):
    """Verify fused SMART builder, map gather, Batch.clone() 3-slab C++ op, and _evaluate_open_loop edge cases."""
    from pufferlib.ocean.benchmark.eval_realism import _evaluate_open_loop
    from pufferlib.prediction.smart.graph_data import Batch, HeteroData, NodeStore

    # 1. Batch.clone() C++ 3-slab fast path isolation + store-mutation cache invalidation
    g1 = HeteroData({
        "agent": NodeStore({
            "position": torch.arange(24, dtype=torch.float32).reshape(4, 3, 2),
            "valid_mask": torch.tensor([True, False, True, True]),
            "type": torch.tensor([0, 1, 2, 0], dtype=torch.int64),
            "num_nodes": 4,
        }),
        "pt_token": NodeStore({
            "position": torch.arange(15, dtype=torch.float32).reshape(5, 3),
            "num_nodes": 5,
        }),
    })
    g2 = HeteroData({
        "agent": NodeStore({
            "position": torch.arange(18, dtype=torch.float32).reshape(3, 3, 2) + 100.0,
            "valid_mask": torch.tensor([True, True, False]),
            "type": torch.tensor([1, 2, 0], dtype=torch.int64),
            "num_nodes": 3,
        }),
        "pt_token": NodeStore({
            "position": torch.arange(9, dtype=torch.float32).reshape(3, 3) + 50.0,
            "num_nodes": 3,
        }),
    })
    b = Batch.from_data_list([g1, g2])
    assert b._slabs is not None
    c1 = b.clone()
    c2 = b.clone()  # hits cached _slab_clone_plan
    assert torch.equal(c1["agent"]["position"], b["agent"]["position"])
    assert torch.equal(c2["agent"]["position"], b["agent"]["position"])
    # Mutating c1 in-place must NOT affect b or c2
    c1["agent"]["position"].add_(999.0)
    c1._slice_dict["agent"]["position"].add_(10)
    assert not torch.equal(c1["agent"]["position"], b["agent"]["position"])
    assert torch.equal(c2["agent"]["position"], b["agent"]["position"])
    assert torch.equal(c2._slice_dict["agent"]["position"], b._slice_dict["agent"]["position"])
    # Replacing a store tensor on source Batch must invalidate cached plan cleanly
    new_pos = torch.full_like(b["agent"]["position"], -7.0)
    b["agent"]["position"] = new_pos
    c3 = b.clone()
    assert torch.equal(c3["agent"]["position"], new_pos)
    c3["agent"]["position"].zero_()
    assert float(b["agent"]["position"].abs().min()) == 7.0

    # 2. smart_build_closed_loop_fused_cpu empty-slot handling + smart_gather_map_slab_cpu parity
    mot = load_motion_codebook()
    from pufferlib.planning.smart import _resolve_motion_handles
    h_veh, h_ped, h_cyc = _resolve_motion_handles(mot)
    N_all = 6
    T_cap = 15
    hx = torch.randn(T_cap, N_all, dtype=torch.float32) * 5.0
    hy = torch.randn(T_cap, N_all, dtype=torch.float32) * 5.0
    hh = torch.randn(T_cap, N_all, dtype=torch.float32) * 0.3
    hvx = torch.ones(T_cap, N_all, dtype=torch.float32)
    hvy = torch.zeros(T_cap, N_all, dtype=torch.float32)
    hval = torch.ones(T_cap, N_all, dtype=torch.bool)
    hw = torch.full((N_all,), 2.0, dtype=torch.float32)
    hl = torch.full((N_all,), 4.5, dtype=torch.float32)
    ha = torch.ones(N_all, dtype=torch.int32)
    m_pt_pos = torch.arange(30, dtype=torch.float32).reshape(10, 3)
    m_pt_traj = torch.arange(60, dtype=torch.float32).reshape(10, 3, 2)
    # Slot 0 has 3 agents, slot 1 is EMPTY (0 agents, 4 map tokens), slot 2 has 3 agents
    out_f = torch.ops.pufferlib.smart_build_closed_loop_fused_cpu(
        hx, hy, hh, hvx, hvy, hval, hw, hl, ha,
        torch.tensor([0, 3, 3], dtype=torch.int64),
        torch.tensor([3, 3, 6], dtype=torch.int64),
        torch.tensor([0, 0, 1], dtype=torch.int64),
        2, 11, 80, 5, h_veh, h_ped, h_cyc, 2.0,
        m_pt_pos, m_pt_traj,
        torch.tensor([0, 3, 7], dtype=torch.int64),
        torch.tensor([3, 7, 10], dtype=torch.int64),
        2,
    )
    c_pt_pos, c_pt_traj = out_f[17], out_f[18]
    # Slot 1 has 0 agents -> center=(0,0) -> map tokens [3:7] must be copied unchanged (not garbage)
    assert torch.equal(c_pt_pos[3:7], m_pt_pos[3:7])
    assert torch.equal(c_pt_traj[3:7], m_pt_traj[3:7])

    # Non-contiguous map gather parity (slots [0, 2] skipping slot 1)
    m_orient = torch.arange(10, dtype=torch.float32)
    m_tok = torch.arange(10, dtype=torch.int64) + 10
    m_ty = torch.arange(10, dtype=torch.int64) % 3
    m_pl = torch.arange(10, dtype=torch.int64) % 4
    m_side = torch.zeros(10, dtype=torch.int64)
    m_v = torch.ones(10, dtype=torch.bool)
    m_p = torch.zeros(10, dtype=torch.bool)
    m_t = torch.ones(10, dtype=torch.bool)
    m_poly = torch.arange(10, dtype=torch.int64)
    g_out = torch.ops.pufferlib.smart_gather_map_slab_cpu(
        m_orient, m_tok, m_ty, m_pl, m_side, m_v, m_p, m_t, m_poly,
        torch.tensor([0, 7], dtype=torch.int64),
        torch.tensor([3, 10], dtype=torch.int64),
        2,
    )
    assert torch.equal(g_out[0], torch.cat([m_orient[0:3], m_orient[7:10]]))
    assert torch.equal(g_out[9], torch.tensor([3, 3], dtype=torch.int64))
    assert torch.equal(g_out[10], torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int64))
    assert torch.equal(g_out[11], torch.tensor([0, 3, 6], dtype=torch.int64))

    # 3. _evaluate_open_loop: non-contiguous map_ids=[1, 3], mutating custom CPU model, R=1 vs R=3 parity
    data_root = _write_split(tmp_path, "testing", n_maps=4, n_agents=6)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(data_root))
    env = Drive(
        num_maps=2, map_ids=[1, 3], split="testing",
        control_mode="control_wosac", init_mode="create_all_valid",
        init_steps=10, episode_length=91, action_type="continuous",
        goal_behavior=3, collision_behavior=0, offroad_behavior=0,
        max_controlled_agents=-1, num_workers=2,
    )

    class _MutatingCustomModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def inference(self, data, greedy=False, temperature=1.0, max_steps=80):
            pos = data["agent"]["position"]
            # Return constant future offset derived from clean pos[:, 10, :] BEFORE mutating input!
            base = pos[:, 10:11, :].clone().expand(-1, 80, -1)
            out_traj = base + 1.0
            out_head = data["agent"]["heading"][:, 10:11].clone().expand(-1, 80)
            # Deliberately corrupt input batch in-place to verify multi-rollout clone isolation!
            pos.add_(5000.0)
            return {"pred_traj": out_traj, "pred_head": out_head}

    _, sim_r1, _, _, _ = _evaluate_open_loop(
        env, "smart", {"greedy": True, "batch_size": 1}, None, 1, 30, 91, _MutatingCustomModel(), None
    )
    _, sim_r3, _, _, _ = _evaluate_open_loop(
        env, "smart", {"greedy": True, "batch_size": 2}, None, 3, 30, 91, _MutatingCustomModel(), None
    )
    # Rollout 0 (R=1 streaming) must match Rollout 0, 1, 2 (R=3 pre-collated + cloned) bit-for-bit!
    for k in ("x", "y", "z", "heading", "id"):
        assert np.array_equal(sim_r1[k][:, 0, :], sim_r3[k][:, 0, :]), f"R=1 vs R=3 r0 mismatch on {k}"
        assert np.array_equal(sim_r3[k][:, 0, :], sim_r3[k][:, 1, :]), f"mutating model corrupted r1 on {k}"
        assert np.array_equal(sim_r3[k][:, 0, :], sim_r3[k][:, 2, :]), f"mutating model corrupted r2 on {k}"
    env.close()


def test_r2_review_skip_metrics_collision_before_offroad_and_ini_matrix(tmp_path: Path, monkeypatch):
    """Verify skip_metrics=2 matches skip_metrics=0 across real INI (cb, ob, gb) combos,
    including simultaneous vehicle-collision + road-edge contact under cb=0, ob=1/2, skip_obs=True.
    """
    import configparser
    import pufferlib

    # Build a synthetic map where two vehicles overlap AND touch a road_edge at reset & step
    traj_len = 91
    overlap_map = {
        "metadata": {"sdc_track_index": 0, "tracks_to_predict": [{"track_index": 0}, {"track_index": 1}]},
        "objects": [
            {
                "id": 1, "type": "vehicle",
                "position": [{"x": 10.0 + 0.1 * t, "y": 0.0, "z": 0.0} for t in range(traj_len)],
                "velocity": [{"x": 1.0, "y": 0.0, "z": 0.0} for _ in range(traj_len)],
                "heading": [0.0] * traj_len, "valid": [1] * traj_len,
                "width": 2.0, "length": 4.5, "height": 1.6,
                "goalPosition": {"x": 60.0, "y": 0.0, "z": 0.0}, "mark_as_expert": 0,
            },
            {
                "id": 2, "type": "vehicle",
                "position": [{"x": 10.5 + 0.1 * t, "y": 0.0, "z": 0.0} for t in range(traj_len)],
                "velocity": [{"x": 1.0, "y": 0.0, "z": 0.0} for _ in range(traj_len)],
                "heading": [0.0] * traj_len, "valid": [1] * traj_len,
                "width": 2.0, "length": 4.5, "height": 1.6,
                "goalPosition": {"x": 60.0, "y": 0.0, "z": 0.0}, "mark_as_expert": 0,
            },
        ],
        "roads": [
            {
                "id": 100, "type": "lane", "map_element_id": 2,
                "geometry": [{"x": float(x), "y": 0.0, "z": 0.0} for x in range(-10, 80, 5)],
                "exit_lanes": [],
            },
            {
                "id": 101, "type": "road_edge", "map_element_id": 15,
                "geometry": [{"x": float(x), "y": 0.0, "z": 0.0} for x in range(-10, 80, 5)],
                "exit_lanes": [],
            },
        ],
    }
    split_dir = tmp_path / "testing"
    split_dir.mkdir(parents=True, exist_ok=True)
    save_map_binary(overlap_map, str(split_dir / "map_000000.bin"), unique_map_id=900, trajectory_length=traj_len)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(tmp_path))

    base_ini = Path(pufferlib.__file__).parent / "config/ocean/drive.ini"
    base_cfg = configparser.ConfigParser()
    base_cfg.read(base_ini)

    def _make_ini(cb: int, ob: int, gb: int) -> str:
        cp = configparser.ConfigParser()
        cp.read_dict({s: dict(base_cfg.items(s)) for s in base_cfg.sections()})
        cp["env"]["collision_behavior"] = str(cb)
        cp["env"]["offroad_behavior"] = str(ob)
        cp["env"]["goal_behavior"] = str(gb)
        ini_p = tmp_path / f"test_cb{cb}_ob{ob}_gb{gb}.ini"
        with ini_p.open("w") as f:
            cp.write(f)
        return str(ini_p)

    for cb, ob, gb in ((0, 1, 2), (0, 2, 2), (1, 1, 2), (2, 2, 3), (2, 0, 4)):
        ini_file = _make_ini(cb, ob, gb)
        for skip_obs in (True, False):
            def _run(skip_m: int):
                e = Drive(
                    num_maps=1, map_ids=[0], split="testing",
                    control_mode="control_wosac", init_mode="create_all_valid",
                    init_steps=10, episode_length=91, action_type="continuous",
                    ini_file=ini_file, skip_observations=skip_obs,
                    max_controlled_agents=-1, num_workers=1,
                )
                if skip_m:
                    binding.vec_set_skip_metrics(e.c_envs, skip_m)
                obs0, _ = e.reset()
                st0 = e.get_state()[0]["entities"][:2]
                reset_flags = [(ent["collision_state"], ent["stopped"], ent["removed"]) for ent in st0]
                obs_hist = [] if skip_obs else [obs0.copy()]
                act = np.tile(np.array([[0.3, 0.0]], dtype=np.float32), (e.num_agents, 1))
                for _ in range(5):
                    ob_i, _, _, _, _ = e.step(act)
                    if not skip_obs:
                        obs_hist.append(ob_i.copy())
                st1 = e.get_state()[0]["entities"][:2]
                step_flags = [(ent["collision_state"], ent["stopped"], ent["removed"]) for ent in st1]
                gstate = e.get_global_agent_state()
                e.close()
                return reset_flags, step_flags, obs_hist, gstate

            r0, s0, o0, g0 = _run(0)
            r2, s2, o2, g2 = _run(2)
            assert r0 == r2, f"reset mismatch cb={cb} ob={ob} gb={gb} skip_obs={skip_obs}: {r0} vs {r2}"
            assert s0 == s2, f"step mismatch cb={cb} ob={ob} gb={gb} skip_obs={skip_obs}: {s0} vs {s2}"
            for k in ("x", "y", "z", "heading"):
                assert np.array_equal(g0[k], g2[k]), f"state {k} mismatch cb={cb} ob={ob} skip_obs={skip_obs}"
            for a, b in zip(o0, o2):
                assert np.array_equal(a, b)
            if cb == 0 and ob in (1, 2):
                # Vehicle collision MUST overwrite offroad so agents are neither stopped nor removed
                assert r2 == [(1, 0, 0), (1, 0, 0)]
                assert s2 == [(1, 0, 0), (1, 0, 0)]


def test_r2_review_batch_clone_invalidation_copy_to_and_cpp_op_guards():
    """Verify Batch.clone() cache invalidation, Batch.copy_to(), and C++ op bounds/contiguity checks."""
    from pufferlib.prediction.smart.graph_data import Batch, HeteroData, NodeStore

    def _make_batch():
        g1 = HeteroData({
            "agent": NodeStore({
                "position": torch.arange(24, dtype=torch.float32).reshape(4, 3, 2),
                "valid_mask": torch.tensor([True, False, True, True]),
                "type": torch.tensor([0, 1, 2, 0], dtype=torch.int64),
                "num_nodes": 4,
            }),
            "pt_token": NodeStore({
                "position": torch.arange(15, dtype=torch.float32).reshape(5, 3),
                "num_nodes": 5,
            }),
        })
        g2 = HeteroData({
            "agent": NodeStore({
                "position": torch.arange(18, dtype=torch.float32).reshape(3, 3, 2) + 100.0,
                "valid_mask": torch.tensor([True, True, False]),
                "type": torch.tensor([1, 2, 0], dtype=torch.int64),
                "num_nodes": 3,
            }),
            "pt_token": NodeStore({
                "position": torch.arange(9, dtype=torch.float32).reshape(3, 3) + 50.0,
                "num_nodes": 3,
            }),
        })
        return Batch.from_data_list([g1, g2])

    # 1. requires_grad_ in-place mutation invalidates slab clone plan
    b1 = _make_batch()
    _ = b1.clone()
    b1["agent"]["position"].requires_grad_(True)
    c1 = b1.clone()
    assert c1["agent"]["position"].requires_grad is True

    # 2. transpose_ in-place mutation invalidates slab clone plan
    b2 = _make_batch()
    _ = b2.clone()
    b2["agent"]["position"].transpose_(0, 1)
    c2 = b2.clone()
    assert c2["agent"]["position"].shape == (3, 7, 2)
    assert torch.equal(c2["agent"]["position"], b2["agent"]["position"])

    # 3. Replacing a node type key in _stores must NOT KeyError in _get_slab_clone_plan
    b3 = _make_batch()
    _ = b3.clone()
    del b3._stores["agent"]
    b3._stores["other"] = NodeStore({"x": torch.tensor([1.0, 2.0])})
    c3 = b3.clone()
    assert "other" in c3 and "agent" not in c3
    assert torch.equal(c3["other"]["x"], torch.tensor([1.0, 2.0]))

    # 4. Duplicate non-slab store tensors must NOT alias after clone() (matches NodeStore.clone)
    b4 = _make_batch()
    shared_extra = torch.tensor([3.0, 4.0])
    b4["agent"]["extra1"] = shared_extra
    b4["agent"]["extra2"] = shared_extra
    c4 = b4.clone()
    assert c4["agent"]["extra1"] is not c4["agent"]["extra2"]
    c4["agent"]["extra1"].fill_(99.0)
    assert torch.equal(c4["agent"]["extra2"], torch.tensor([3.0, 4.0]))

    # 5. Batch.copy_to("cpu") and HeteroData.copy_to("cpu") leave source unmutated and independent
    b5 = _make_batch()
    b5_copy = b5.copy_to("cpu")
    b5_copy["agent"]["position"].add_(123.0)
    assert not torch.equal(b5["agent"]["position"], b5_copy["agent"]["position"])
    h5 = HeteroData({"agent": NodeStore({"pos": torch.tensor([1.0, 2.0])})})
    h5_copy = h5.copy_to("cpu")
    h5_copy["agent"]["pos"].fill_(9.0)
    assert torch.equal(h5["agent"]["pos"], torch.tensor([1.0, 2.0]))

    # 6. C++ op guards: strided smart_gather_map_slab_cpu, scatter/init/clone bounds checks
    strided = torch.arange(20, dtype=torch.float32)[::2]
    i10 = torch.arange(10, dtype=torch.int64)
    b10 = torch.ones(10, dtype=torch.bool)
    g_out = torch.ops.pufferlib.smart_gather_map_slab_cpu(
        strided, i10, i10, i10, i10, b10, b10, b10, i10,
        torch.tensor([0, 5], dtype=torch.int64),
        torch.tensor([3, 8], dtype=torch.int64),
        2,
    )
    assert torch.equal(g_out[0], torch.tensor([0.0, 2.0, 4.0, 10.0, 12.0, 14.0]))
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.smart_gather_map_slab_cpu(
            torch.zeros((10, 2)), i10, i10, i10, i10, b10, b10, b10, i10,
            torch.tensor([0]), torch.tensor([5]), 1,
        )
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.wosac_open_loop_scatter_mt_cpu(
            torch.zeros((2, 5, 3)), torch.zeros((2, 5)),
            torch.tensor([0]), torch.tensor([0]), torch.tensor([0.0]), torch.tensor([0.0]),
            torch.zeros((2, 1, 10)), torch.zeros((2, 1, 10)), torch.zeros((2, 1, 10)),
            0, 2, 5, 0, 1,
        )
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.wosac_open_loop_init_hist_mt_cpu(
            torch.zeros((2, 1, 10)), torch.zeros((2, 1, 10)),
            torch.zeros((2, 1, 10)), torch.zeros((2, 1, 10)),
            torch.zeros((2, 1, 10)), torch.zeros((2, 1, 10)),
            torch.zeros((2, 1, 10)), torch.zeros((2, 1, 10)),
            torch.zeros(2, dtype=torch.bool), -1, 1,
        )
    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.clone_batch_3slab_cpu(
            torch.zeros(4, dtype=torch.float32),
            torch.zeros(4, dtype=torch.int64),
            torch.zeros(4, dtype=torch.bool),
            [0], [2], [4], [4], [1], 1,  # off+numel = 6 > 4
        )


def test_r2_review_wavefront_smart_empty_slots_and_param_free_models(tmp_path: Path, monkeypatch):
    """Verify _WavefrontSMARTAdapter empty-slot/invalid-ego safety and parameter-free custom models."""
    from pufferlib.ocean.benchmark.eval_realism import _evaluate_open_loop
    from pufferlib.planning.smart import _WavefrontSMARTAdapter, _preload_smart_maps_batch
    from pufferlib.prediction.smart.prediction_model import PredictionModel

    data_root = _write_split(tmp_path, "testing", n_maps=3, n_agents=4)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(data_root))

    # 1. Parameter-free custom nn.Module works in SMARTPlanner.__init__ and _WavefrontSMARTAdapter
    class _ParamFreeWavefrontModel(torch.nn.Module):
        def inference(self, data, greedy=True, temperature=1.0, max_steps=80):
            n = int(data["agent"]["position"].shape[0])
            # Emit large non-zero trajectory (+10m in +x) so any stolen prediction is unmistakable
            traj = torch.zeros((n, max_steps, 2), dtype=torch.float32)
            traj[:, :, 0] = 10.0
            return {"pred_traj": traj, "pred_head": torch.zeros((n, max_steps), dtype=torch.float32)}

    env = Drive(
        num_maps=3, map_ids=[0, 1, 2], split="testing",
        control_mode="control_wosac", init_mode="create_all_valid",
        init_steps=10, episode_length=91, action_type="continuous",
        goal_behavior=3, collision_behavior=0, offroad_behavior=0,
        max_controlled_agents=-1, num_workers=1,
    )
    env.reset()
    cfg = SMARTConfig(repredict_interval=2)
    m_cb = load_motion_codebook()
    map_cb = load_map_codebook()
    lb = np.array([-1.0, -1.0], dtype=np.float32)
    ub = np.array([1.0, 1.0], dtype=np.float32)
    pf_model = _ParamFreeWavefrontModel()
    planners = [
        SMARTPlanner(env, 0, lb, ub, cfg, model=pf_model, motion_codebook_data=m_cb, map_codebook=map_cb, map_env_index=i)
        for i in range(3)
    ]
    bpaths = [str(tmp_path / "testing" / f"map_{i:06d}.bin") for i in range(3)]
    for p, (bkey, mdata, objs) in zip(planners, _preload_smart_maps_batch(bpaths, map_cb, T_hist=11)):
        p.map_data = mdata
        p._scenario_objects = objs
        p._map_loaded = True
        p._loaded_bin_key = bkey
    ego_idx_arr = np.zeros(3, dtype=np.int32)
    adapter = _WavefrontSMARTAdapter.try_create(env, planners, [0, 1, 2], ego_idx_arr)
    assert adapter is not None
    active_mask = np.ones(3, dtype=np.uint8)
    acts0, ok0, _, fail0 = adapter.step(0, active_mask)
    assert not fail0 and ok0 == [0, 1, 2] and np.all(acts0[:, 0] > 0.0)

    # Inject empty slots 0 and 2 (all agents invalid across entire T_hist window) while slot 1 stays valid
    a0, a1, a2, a3 = [int(x) for x in env.agent_offsets]
    orig_get = binding.vec_get_global_agent_state

    def _patched_get_empty02(c_envs, x, y, z, h, ids, ln, wid, typ):
        orig_get(c_envs, x, y, z, h, ids, ln, wid, typ)
        x[a0:a1] = -10000.0
        x[a2:a3] = -10000.0

    adapter._flat_hvalid[:, a0:a1] = False
    adapter._flat_hvalid[:, a2:a3] = False
    monkeypatch.setattr(binding, "vec_get_global_agent_state", _patched_get_empty02)
    acts2, ok2, _, fail2 = adapter.step(2, active_mask)
    assert not fail2 and ok2 == [0, 1, 2]
    # Empty slots 0 and 2 must NOT crash and must NOT steal slot 1's prediction (must be neutral [0, 0])
    assert np.allclose(acts2[0], [0.0, 0.0])
    assert np.allclose(acts2[2], [0.0, 0.0])
    assert acts2[1, 0] > 0.0

    # Now make ONLY ego invalid across entire T_hist window in slot 1 while other agents remain valid
    def _patched_get_ego_invalid(c_envs, x, y, z, h, ids, ln, wid, typ):
        orig_get(c_envs, x, y, z, h, ids, ln, wid, typ)
        x[a1] = -10000.0

    adapter._flat_hvalid[:, a1] = False
    monkeypatch.setattr(binding, "vec_get_global_agent_state", _patched_get_ego_invalid)
    acts4, ok4, _, fail4 = adapter.step(4, active_mask)
    assert not fail4 and ok4 == [0, 1, 2]
    assert np.allclose(acts4[1], [0.0, 0.0])

    # Now make ALL slots empty (M_tot == 0) on repredict step 6 -> stale _ego_pred_pos must be cleared
    def _patched_get_all_empty(c_envs, x, y, z, h, ids, ln, wid, typ):
        orig_get(c_envs, x, y, z, h, ids, ln, wid, typ)
        x[:] = -10000.0

    adapter._flat_hvalid[:] = False
    monkeypatch.setattr(binding, "vec_get_global_agent_state", _patched_get_all_empty)
    acts6, ok6, _, fail6 = adapter.step(6, active_mask)
    assert not fail6 and ok6 == [0, 1, 2]
    assert np.allclose(acts6, 0.0)
    monkeypatch.setattr(binding, "vec_get_global_agent_state", orig_get)

    # 2. Subclass of PredictionModel mutating batch in-place in _evaluate_open_loop must still be isolated
    class _MutatingPredSubclass(PredictionModel):
        def __init__(self):
            torch.nn.Module.__init__(self)

        def inference(self, data, greedy=False, temperature=1.0, max_steps=80):
            pos = data["agent"]["position"]
            base = pos[:, 10:11, :].clone().expand(-1, 80, -1) + 2.0
            head = data["agent"]["heading"][:, 10:11].clone().expand(-1, 80)
            pos.add_(1000.0)
            return {"pred_traj": base, "pred_head": head}

    _, sim_sub, _, _, _ = _evaluate_open_loop(
        env, "smart", {"greedy": True, "batch_size": 2}, None, 3, 25, 91, _MutatingPredSubclass(), None
    )
    assert np.array_equal(sim_sub["x"][:, 0, :], sim_sub["x"][:, 1, :])
    assert np.array_equal(sim_sub["x"][:, 0, :], sim_sub["x"][:, 2, :])
    env.close()


def test_r2_review_lazy_array_copy_falsy_hardware_cuda_probe_and_action_shape(tmp_path: Path, monkeypatch):
    """Verify BbxFloatList/IntList __array__(copy=0), hardware CUDA probe, and action shape guard."""
    from pufferlib import hardware as hw_mod
    from pufferlib.evaluation.collision_classifier import CollisionType, is_at_fault

    data_root = _write_split(tmp_path, "testing", n_maps=2, n_agents=4)
    monkeypatch.setenv("DRIVE_BINARIES_DATA_ROOT", str(data_root))

    env = Drive(
        num_maps=2, map_ids=[0, 1], split="testing",
        control_mode="control_wosac", init_mode="create_all_valid",
        init_steps=10, episode_length=91, action_type="continuous",
        goal_behavior=3, collision_behavior=0, offroad_behavior=0,
        max_controlled_agents=-1, num_workers=2,
    )
    env.reset()
    st = env.get_state()[0]["entities"][0]
    tx, tv = st["traj_x"], st["traj_valid"]
    # Falsy copy values (0, np.False_) must raise ValueError just like copy=False
    for falsy in (False, 0, np.False_):
        with pytest.raises(ValueError):
            tx.__array__(copy=falsy)
        with pytest.raises(ValueError):
            tv.__array__(copy=falsy)
    # Direct float32 / int32 fast paths match 0-ULP
    assert np.array_equal(np.asarray(tx, dtype=np.float32), np.array(list(tx), dtype=np.float32))
    assert np.array_equal(np.asarray(tv, dtype=np.int32), np.array(list(tv), dtype=np.int32))

    # Oversized action array must raise ValueError in collect_custom_policy_rollouts
    bad_act = np.zeros((env.num_agents + 5, 2), dtype=np.float32)
    with pytest.raises(ValueError):
        collect_custom_policy_rollouts(env, lambda s, e, o: bad_act, num_rollouts=1, sim_steps=3)

    # is_at_fault lateral drift + lane divider parity with lazy entities
    ego_ent = {"x": 10.0, "y": 0.0, "heading": 0.0, "width": 2.0, "type": 1}
    other_ent = {"x": 10.0, "y": 2.2, "heading": 0.0, "width": 2.0, "type": 1}
    ents = env.get_state()[0]["entities"]
    # No lateral drift -> False
    assert is_at_fault(
        CollisionType.ACTIVE_LATERAL_COLLISION, ego_ent, other_ent,
        entities=ents, ego_position_history=[(9.0, 0.0), (10.0, 0.0)],
    ) is False
    env.close()

    # recommend_realism_config(metrics_device="cuda") MUST set probe_gpus=True
    seen_probe_gpus = []
    orig_probe = hw_mod.probe_hardware

    def _spy_probe(*args, **kwargs):
        seen_probe_gpus.append(kwargs.get("probe_gpus", True))
        return orig_probe(*args, **{**kwargs, "probe_gpus": False})

    monkeypatch.setattr(hw_mod, "probe_hardware", _spy_probe)
    hw_mod.recommend_realism_config(planner_type="idm", metrics_device="cuda")
    assert seen_probe_gpus == [True]
    seen_probe_gpus.clear()
    hw_mod.recommend_realism_config(planner_type="idm", metrics_device="cpu")
    assert seen_probe_gpus == [False]


