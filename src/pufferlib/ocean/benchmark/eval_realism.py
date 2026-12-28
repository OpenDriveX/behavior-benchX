# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""
WOSAC Realism Evaluation for Drive Planners.

Evaluates how well a single planner matches distributional properties of
human driving behavior using WOSAC (Waymo Open Sim Agents Challenge) metrics.

ALL agents in the scene are controlled by the same planner — no ego/traffic
distinction.

Usage:
    python pufferlib/ocean/benchmark/eval_realism.py --planner.type idm --map-ids 0-19
    python pufferlib/ocean/benchmark/eval_realism.py --planner.type smart --map-ids 0-19
    python pufferlib/ocean/benchmark/eval_realism.py --planner.type ppo --map-ids 0-19 \
        --planner.ppo.weights-path path/to/weights.pt
"""

import argparse
import ast
import configparser
import contextlib
import gc
import json
import logging
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from typing import Dict, Any

import numpy as np
import torch

log = logging.getLogger("realism")


# ---------------------------------------------------------------------------
# Visualization helpers
# ---------------------------------------------------------------------------

def _render_viz_step(env, step_idx, rollout_idx, sim_steps, viz_maps, output_dir,
                     planners=None):
    """Render per-map visualization for the current step."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pufferlib.viz import plot_simulator_state

    states = env.get_state()
    if isinstance(states, dict):
        states = [states]

    n = min(viz_maps, len(states))
    for map_i in range(n):
        map_viz_dir = os.path.join(output_dir, f"map_{map_i:03d}", f"rollout_{rollout_idx:03d}")
        os.makedirs(map_viz_dir, exist_ok=True)

        fig, ax = plt.subplots(figsize=(12, 12))
        plot_simulator_state(states[map_i], ax=ax)

        # Overlay SMART predicted trajectories (transform global -> state coords)
        if planners is not None and map_i < len(planners):
            planner = planners[map_i]
            if planner._predicted_positions is not None:
                t = planner.history.num_steps - 1
                state = states[map_i]
                entities = state.get("entities", [])
                active = state.get("active_agent_indices", [])
                if t >= 0 and active:
                    N = planner._predicted_positions.shape[0]
                    for j in range(min(N, len(active))):
                        entity_idx = active[j]
                        if entity_idx >= len(entities):
                            continue
                        entity = entities[entity_idx]
                        local_x = entity.get("x", 0)
                        local_y = entity.get("y", 0)
                        if local_x < -9000:  # removed agent
                            continue
                        global_x = planner.history.position[j, t, 0]
                        global_y = planner.history.position[j, t, 1]
                        offset = np.array([global_x - local_x, global_y - local_y],
                                          dtype=np.float32)
                        traj = planner._predicted_positions[j] - offset  # (80, 2)
                        ax.plot(traj[:, 0], traj[:, 1], '-', color='red',
                                alpha=0.3, linewidth=1, zorder=50)

        ax.set_title(f"Map {map_i} | Rollout {rollout_idx + 1} | Step {step_idx + 1}/{sim_steps}")
        fig.tight_layout()
        fig.savefig(os.path.join(map_viz_dir, f"step_{step_idx:03d}.png"), dpi=100)
        plt.close(fig)


def _create_gif(image_dir, output_path, fps=10):
    """Create GIF from step PNGs in a directory."""
    import glob as globlib
    from PIL import Image

    pattern = os.path.join(image_dir, "step_*.png")
    image_files = sorted(globlib.glob(pattern))
    if not image_files:
        return

    frames = [Image.open(f) for f in image_files]
    duration = int(1000 / fps)
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration,
        loop=0,
    )


# ---------------------------------------------------------------------------
# Config loading (mirrors registry.py pattern but uses realism.ini)
# ---------------------------------------------------------------------------

_CONFIG_DIR = os.path.join(
    os.path.dirname(os.path.realpath(__file__)), "..", "..", "config"
)
_DEFAULT_CONFIG = os.path.join(_CONFIG_DIR, "realism.ini")


def _puffer_type(value):
    try:
        return ast.literal_eval(value)
    except Exception:
        return value


def _build_nested_dict(flat: Dict[str, Any]) -> Dict[str, Any]:
    result = defaultdict(dict)
    for key, value in flat.items():
        parts = key.split(".")
        node = result
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return dict(result)


def load_realism_config(argv=None) -> Dict[str, Any]:
    """Load realism config from INI + CLI overrides."""
    p = configparser.ConfigParser()
    p.read(_DEFAULT_CONFIG)

    parser = argparse.ArgumentParser(
        description="WOSAC Realism Evaluation for Drive Planners",
    )

    for section in p.sections():
        for key in p[section]:
            fmt = f"--{section}.{key}"
            default = _puffer_type(p[section][key])
            parser.add_argument(fmt.replace("_", "-"), default=default, type=_puffer_type)

    parser.add_argument("--map-ids", type=str, default=None,
                        help="Map IDs: 'all', range '0-100', or comma-separated '0,5,10'")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--config", type=str, default=None,
                        help="Path to custom realism.ini")

    args = vars(parser.parse_args(argv))

    custom_config = args.pop("config", None)
    if custom_config and os.path.isfile(custom_config):
        p2 = configparser.ConfigParser()
        p2.read([_DEFAULT_CONFIG, custom_config])
        for section in p2.sections():
            for key in p2[section]:
                flat_key = f"{section}.{key}"
                if flat_key not in args or args[flat_key] == _puffer_type(p[section].get(key, "")):
                    args[flat_key] = _puffer_type(p2[section][key])

    map_ids_str = args.pop("map_ids", None)
    output_dir = args.pop("output_dir", None)

    config = _build_nested_dict(args)
    config["map_ids"] = map_ids_str
    config["output_dir"] = output_dir
    return config


# ---------------------------------------------------------------------------
# Map ID parsing (same as eval.py)
# ---------------------------------------------------------------------------

def _parse_map_ids(map_ids_str, split):
    data_root = os.environ.get("DRIVE_BINARIES_DATA_ROOT", "")
    split_dir = os.path.join(data_root, split)

    if map_ids_str is None or map_ids_str.lower() == "all":
        if os.path.isdir(split_dir):
            bin_files = sorted(f for f in os.listdir(split_dir) if f.endswith(".bin"))
            return list(range(len(bin_files)))
        log.error("Split directory not found: %s", split_dir)
        sys.exit(1)

    if "-" in map_ids_str and "," not in map_ids_str:
        start, end = map_ids_str.split("-")
        return list(range(int(start.strip()), int(end.strip()) + 1))

    return [int(x.strip()) for x in map_ids_str.split(",")]


# ---------------------------------------------------------------------------
# Planner creation (all agents, single planner type)
# ---------------------------------------------------------------------------

def _create_all_agent_planner(planner_type, type_cfg, env, num_agents, action_config, episode_length,
                               smart_model=None, smart_codebooks=None, map_env_index=0):
    """Create a planner that controls ALL agents in the scene.

    Returns a callable: step(current_step, obs) -> actions (num_agents, 2)
    """
    ac_lb, ac_ub = action_config.bounds

    if planner_type == "idm":
        from pufferlib.planning.idm import IDMPlanner
        agent_indices = list(range(num_agents))
        horizon = int(type_cfg.get("horizon", 40))
        tv = float(type_cfg.get("target_velocity", 15.0))
        planner = IDMPlanner(
            env=env, agent_indices=agent_indices, horizon=horizon,
            action_lb=ac_lb, action_ub=ac_ub, target_velocity=tv,
        )
        neutral = np.zeros((num_agents, 2), dtype=np.float32)

        def step_fn(current_step, obs):
            return neutral

        step_fn.reset = planner.reset
        return step_fn

    elif planner_type == "smart":
        from pufferlib.hardware import resolve_device
        from pufferlib.planning.smart import SMARTConfig, SMARTPlanner

        smart_cfg = SMARTConfig(
            weights_path=str(type_cfg.get("weights_path", "")),
            device=resolve_device(type_cfg.get("device", "auto"), workload="smart_inference"),
            temperature=float(type_cfg.get("temperature", 1.0)),
            greedy=bool(type_cfg.get("greedy", False)),
            repredict_interval=int(type_cfg.get("repredict_interval", 1)),
        )
        planner = SMARTPlanner(
            env=env, agent_idx=0, action_lb=ac_lb, action_ub=ac_ub, config=smart_cfg,
            model=smart_model,
            motion_codebook_data=smart_codebooks[0] if smart_codebooks else None,
            map_codebook=smart_codebooks[1] if smart_codebooks else None,
            map_env_index=map_env_index,
        )

        def step_fn(current_step, obs):
            # Single-agent call triggers history recording + inference
            planner.plan(current_step=current_step, obs=obs[0])
            # Extract actions for ALL agents from cached predictions
            all_indices = np.arange(num_agents, dtype=np.int32)
            return planner._positions_to_actions(all_indices, current_step)

        step_fn.reset = planner.reset
        return step_fn

    elif planner_type == "ppo":
        from pufferlib.hardware import resolve_device
        from pufferlib.planning.policy import PPOConfig, PPOPlanner

        ppo_cfg = PPOConfig(
            weights_path=str(type_cfg.get("weights_path", "")),
            device=resolve_device(type_cfg.get("device", "auto"), workload="ppo_inference"),
            stochastic=bool(type_cfg.get("stochastic", False)),
            temperature=float(type_cfg.get("temperature", 1.0)),
        )
        planner = PPOPlanner(
            env=env, agent_idx=0, action_lb=ac_lb, action_ub=ac_ub, config=ppo_cfg,
        )

        def step_fn(current_step, obs):
            # Batch inference for all agents
            return planner.plan(current_step=current_step, obs=obs)

        step_fn.reset = planner.reset
        return step_fn

    elif planner_type == "constant_velocity":
        neutral = np.zeros((num_agents, 2), dtype=np.float32)

        def step_fn(current_step, obs):
            return neutral

        step_fn.reset = lambda: None
        return step_fn

    elif planner_type == "pdm":
        from pufferlib.planning.pdm import PDMPlanner, PDMConfig
        vf = type_cfg.get("velocity_fractions", (0.2, 0.4, 0.6, 0.8, 1.0))
        lo = type_cfg.get("lateral_offsets", (-1.0, 0.0, 1.0))
        pdm_cfg = PDMConfig(
            horizon=int(type_cfg.get("horizon", 40)),
            episode_length=episode_length,
            velocity_fractions=tuple(vf) if not isinstance(vf, tuple) else vf,
            lateral_offsets=tuple(lo) if not isinstance(lo, tuple) else lo,
            proposal_other_planner=str(type_cfg.get("proposal_other", "constant_velocity")),
        )
        log.warning("PDM is a single-agent planner — only agent 0 will be actively controlled. "
                     "Other agents get neutral actions.")
        planner = PDMPlanner(
            env=env, agent_idx=0, action_lb=ac_lb, action_ub=ac_ub,
            config=pdm_cfg, other_planner=None,
        )

        def step_fn(current_step, obs):
            actions = np.zeros((num_agents, 2), dtype=np.float32)
            actions[0] = planner.plan(current_step=current_step, obs=obs[0])
            return actions

        step_fn.reset = planner.reset
        return step_fn

    else:
        raise ValueError(f"Unknown planner type: {planner_type}")


def _generate_random_trajectories(gt, num_rollouts, sim_steps):
    """Generate WOSAC 2023 kinematic random baseline trajectories.

    Samples (dx, dy, d_heading) from N(mu=1.0, sigma=0.1) at each timestep
    and propagates in the agent's local coordinate frame. No simulator needed.
    """
    num_agents = gt["x"].shape[0]

    # Initial positions from GT (step 0)
    x0 = gt["x"][:, 0, 0]       # (num_agents,)
    y0 = gt["y"][:, 0, 0]
    h0 = gt["heading"][:, 0, 0]

    sim = {
        "x": np.zeros((num_agents, num_rollouts, sim_steps), dtype=np.float32),
        "y": np.zeros((num_agents, num_rollouts, sim_steps), dtype=np.float32),
        "z": np.zeros((num_agents, num_rollouts, sim_steps), dtype=np.float32),
        "heading": np.zeros((num_agents, num_rollouts, sim_steps), dtype=np.float32),
        "id": np.zeros((num_agents, num_rollouts, sim_steps), dtype=np.int32),
    }
    # All steps are valid (no simulator removal)
    sim_valid = np.ones((num_agents, num_rollouts, sim_steps), dtype=bool)

    for r in range(num_rollouts):
        # Sample random deltas: shape (num_agents, sim_steps, 3) for (dx, dy, d_heading)
        samples = np.random.normal(loc=1.0, scale=0.1, size=(num_agents, sim_steps, 3)).astype(np.float32)

        x = x0.copy()
        y = y0.copy()
        h = h0.copy()

        for t in range(sim_steps):
            sim["x"][:, r, t] = x
            sim["y"][:, r, t] = y
            sim["heading"][:, r, t] = h
            sim["id"][:, r, t] = gt["id"][:, 0]

            dx = samples[:, t, 0]
            dy = samples[:, t, 1]
            dh = samples[:, t, 2]

            # Propagate in agent's local frame
            cos_h = np.cos(h)
            sin_h = np.sin(h)
            x += dx * cos_h - dy * sin_h
            y += dx * sin_h + dy * cos_h
            h += dh

    return sim, sim_valid


# ---------------------------------------------------------------------------
# Batch evaluation for a single map (legacy path)
# ---------------------------------------------------------------------------

def _evaluate_single_map(env, map_id, map_idx, planner_type, type_cfg, action_config,
                          num_rollouts, sim_steps, episode_length,
                          smart_model=None, smart_codebooks=None):
    """Run rollouts for a single map. Returns (gt, sim, sim_valid, agent_state, road_edges)."""
    obs, _ = env.reset()
    num_agents = env.num_agents

    gt = env.get_ground_truth_trajectories()
    agent_state = env.get_global_agent_state()
    road_edges = env.get_road_edge_polylines()

    if planner_type == "random":
        map_sim, map_sim_valid = _generate_random_trajectories(gt, num_rollouts, sim_steps)
    else:
        map_sim = {
            "x": np.zeros((num_agents, num_rollouts, sim_steps), dtype=np.float32),
            "y": np.zeros((num_agents, num_rollouts, sim_steps), dtype=np.float32),
            "z": np.zeros((num_agents, num_rollouts, sim_steps), dtype=np.float32),
            "heading": np.zeros((num_agents, num_rollouts, sim_steps), dtype=np.float32),
            "id": np.zeros((num_agents, num_rollouts, sim_steps), dtype=np.int32),
        }
        map_sim_valid = np.ones((num_agents, num_rollouts, sim_steps), dtype=bool)

        # Create planner ONCE outside rollout loop (shared model, no reload)
        step_fn = _create_all_agent_planner(
            planner_type, type_cfg, env, num_agents, action_config, episode_length,
            smart_model=smart_model, smart_codebooks=smart_codebooks,
        )

        for rollout_idx in range(num_rollouts):
            obs, _ = env.reset()
            step_fn.reset()

            for step_idx in range(sim_steps):
                state = env.get_global_agent_state()
                map_sim["x"][:, rollout_idx, step_idx] = state["x"][:num_agents]
                map_sim["y"][:, rollout_idx, step_idx] = state["y"][:num_agents]
                map_sim["z"][:, rollout_idx, step_idx] = state["z"][:num_agents]
                map_sim["heading"][:, rollout_idx, step_idx] = state["heading"][:num_agents]
                map_sim["id"][:, rollout_idx, step_idx] = state["id"][:num_agents]

                obs = np.atleast_2d(obs)
                actions = step_fn(step_idx, obs)
                actions = np.atleast_2d(actions)

                if actions.shape[0] < num_agents:
                    full_actions = np.zeros((num_agents, 2), dtype=np.float32)
                    full_actions[:actions.shape[0]] = actions
                    actions = full_actions

                obs, rewards, dones, truncs, infos = env.step(actions[:num_agents])

            # Detect removed agents (x=-10000 means removed/invalid)
            for agent_i in range(num_agents):
                x0 = map_sim["x"][agent_i, rollout_idx, 0]
                # Agent already invalid at start
                if x0 < -9000:
                    map_sim_valid[agent_i, rollout_idx, :] = False
                    continue
                for t in range(1, sim_steps):
                    xt = map_sim["x"][agent_i, rollout_idx, t]
                    if xt < -9000 or abs(xt - x0) > 5000:
                        map_sim_valid[agent_i, rollout_idx, t:] = False
                        break

        del step_fn

    return gt, map_sim, map_sim_valid, agent_state, road_edges


# ---------------------------------------------------------------------------
# Batch map evaluation
# ---------------------------------------------------------------------------

def _detect_sim_valid(x_arr: np.ndarray) -> np.ndarray:
    """Vectorized removed/invalid agent mask matching upstream threshold logic.

    x_arr: (..., sim_steps) float array of world x positions.
    Returns bool array of same shape where:
      - x[..., 0] < -9000 marks the entire trajectory False
      - first t >= 1 with x[..., t] < -9000 or abs(x[..., t] - x[..., 0]) > 5000
        marks t: False.
    """
    if x_arr.shape[-1] == 0:
        return np.ones(x_arr.shape, dtype=bool)
    x0 = x_arr[..., :1]
    nonfinite = ~np.isfinite(x_arr)
    with np.errstate(invalid="ignore"):
        bad = nonfinite | (x_arr < -9000.0) | (np.abs(x_arr - x0) > 5000.0)
        bad[..., 0] = nonfinite[..., 0] | (x_arr[..., 0] < -9000.0)
    return ~np.logical_or.accumulate(bad, axis=-1)


def _alloc_state_bufs(num_agents: int) -> dict[str, np.ndarray]:
    return {
        "x": np.empty(num_agents, dtype=np.float32),
        "y": np.empty(num_agents, dtype=np.float32),
        "z": np.empty(num_agents, dtype=np.float32),
        "heading": np.empty(num_agents, dtype=np.float32),
        "id": np.empty(num_agents, dtype=np.int32),
        "length": np.empty(num_agents, dtype=np.float32),
        "width": np.empty(num_agents, dtype=np.float32),
        "type": np.empty(num_agents, dtype=np.int32),
    }


def _record_state_step(env, state_bufs, map_sim, rollout_idx: int, step_idx: int, total_agents: int) -> None:
    if hasattr(env, "c_envs"):
        from pufferlib.ocean.drive import binding

        if (
            hasattr(binding, "vec_record_global_agent_state_step")
            and map_sim["x"].flags.c_contiguous
            and map_sim["x"].shape[0] == getattr(env, "num_agents", total_agents)
            and state_bufs["id"].shape[0] == map_sim["x"].shape[0]
        ):
            id_buf = state_bufs["id"] if (rollout_idx == 0 and step_idx == 0) else None
            binding.vec_record_global_agent_state_step(
                env.c_envs,
                int(rollout_idx),
                int(step_idx),
                map_sim["x"],
                map_sim["y"],
                map_sim["z"],
                map_sim["heading"],
                id_buf,
            )
            if id_buf is not None:
                map_sim["id"][:] = id_buf[:total_agents, None, None]
            return

        binding.vec_get_global_agent_state(
            env.c_envs,
            state_bufs["x"],
            state_bufs["y"],
            state_bufs["z"],
            state_bufs["heading"],
            state_bufs["id"],
            state_bufs["length"],
            state_bufs["width"],
            state_bufs["type"],
        )
        st = state_bufs
    else:
        st = env.get_global_agent_state()
    map_sim["x"][:, rollout_idx, step_idx] = st["x"][:total_agents]
    map_sim["y"][:, rollout_idx, step_idx] = st["y"][:total_agents]
    map_sim["z"][:, rollout_idx, step_idx] = st["z"][:total_agents]
    map_sim["heading"][:, rollout_idx, step_idx] = st["heading"][:total_agents]
    map_sim["id"][:, rollout_idx, step_idx] = st["id"][:total_agents]


def _alloc_sim_dicts(total_agents: int, num_rollouts: int, sim_steps: int, with_id: bool = True) -> dict:
    return {
        "x": np.empty((total_agents, num_rollouts, sim_steps), dtype=np.float32),
        "y": np.empty((total_agents, num_rollouts, sim_steps), dtype=np.float32),
        "z": np.empty((total_agents, num_rollouts, sim_steps), dtype=np.float32),
        "heading": np.empty((total_agents, num_rollouts, sim_steps), dtype=np.float32),
        "id": np.empty((total_agents, num_rollouts, sim_steps), dtype=np.int32) if with_id else None,
    }


def _alloc_stage_arrays(sim_steps: int, total_agents: int) -> tuple:
    return (
        np.empty((sim_steps, total_agents), dtype=np.float32),
        np.empty((sim_steps, total_agents), dtype=np.float32),
        np.empty((sim_steps, total_agents), dtype=np.float32),
        np.empty((sim_steps, total_agents), dtype=np.float32),
    )


def _step_env_tick(env, env_rf: int) -> None:
    env.tick += 1
    if env_rf > 0 and env.tick % env_rf == 0:
        env.truncations[:] = 1.0


def _wosac_skip_metrics_safe(env) -> bool:
    """Return True when skip_metrics=2 (physics-only fast path, no reward/lane math) is bit-exact for WOSAC."""
    return (
        hasattr(env, "c_envs")
        and getattr(env, "collision_behavior", 1) in (0, 1, 2)
        and getattr(env, "offroad_behavior", 1) in (0, 1, 2)
        and getattr(env, "goal_behavior", 0) in (2, 3, 4)
        and not getattr(env, "reward_conditioning", 0)
    )


def _alloc_and_fill_sim_id(id_1d: np.ndarray, num_rollouts: int, sim_steps: int, num_workers: int = 1) -> np.ndarray:
    """Allocate a writeable C-contiguous int32 (N, R, T) id array filled in parallel C."""
    from pufferlib.ocean.drive import binding

    src = np.ascontiguousarray(id_1d, dtype=np.int32).reshape(-1)
    n = int(src.shape[0])
    out = np.empty((n, int(num_rollouts), int(sim_steps)), dtype=np.int32)
    if n > 0 and num_rollouts > 0 and sim_steps > 0:
        if hasattr(binding, "vec_wosac_fill_id"):
            binding.vec_wosac_fill_id(src, out, max(1, int(num_workers)))
        else:
            out[:] = src[:, np.newaxis, np.newaxis]
    return out


def _run_stepped_rollouts(
    env, num_rollouts, sim_steps, total_agents, map_sim, map_sim_valid,
    reset_fn, step_fn, *, viz=False, viz_maps=0, output_dir=None, viz_planners=None, log_progress=False,
):
    state_bufs = _alloc_state_bufs(env.num_agents)
    for rollout_idx in range(num_rollouts):
        obs, _ = env.reset()
        reset_fn()
        t_rollout = time.perf_counter()

        for step_idx in range(sim_steps):
            _record_state_step(env, state_bufs, map_sim, rollout_idx, step_idx, total_agents)
            actions = step_fn(step_idx, obs)
            obs, *_ = env.step(actions[:total_agents])

            if viz and viz_maps > 0:
                _render_viz_step(env, step_idx, rollout_idx, sim_steps, viz_maps, output_dir, planners=viz_planners)
            if log_progress:
                elapsed = time.perf_counter() - t_rollout
                eta = (elapsed / (step_idx + 1)) * (sim_steps - step_idx - 1)
                log.info("  Rollout %d/%d  Step %d/%d  (%.1fs elapsed, ETA %.0fs)",
                         rollout_idx + 1, num_rollouts, step_idx + 1, sim_steps, elapsed, eta)

        map_sim_valid[:, rollout_idx, :] = _detect_sim_valid(map_sim["x"][:, rollout_idx, :])
        if viz and viz_maps > 0:
            _save_rollout_gifs(output_dir, rollout_idx, viz_maps, env.num_envs)


_CONDITIONED_PLANNERS = (
    "conditioned",
    "conditioned_mix",
    "conditioned_aggr",
    "conditioned_normal",
    "conditioned_caut",
)
_PPO_FAMILY_PLANNERS = ("ppo", "ppo_nogoal", *_CONDITIONED_PLANNERS)


def _save_rollout_gifs(output_dir, rollout_idx, viz_maps, num_envs):
    """Create per-map GIFs from rendered step frames for one rollout."""
    n_viz = min(viz_maps, num_envs)
    for map_i in range(n_viz):
        img_dir = os.path.join(output_dir, f"map_{map_i:03d}", f"rollout_{rollout_idx:03d}")
        gif_path = os.path.join(output_dir, f"map_{map_i:03d}", f"rollout_{rollout_idx:03d}.gif")
        _create_gif(img_dir, gif_path)
    log.info("  Saved viz GIFs for %d maps", n_viz)


def _run_ppo_family_rollouts(
    env,
    planner_type,
    type_cfg,
    num_rollouts,
    sim_steps,
    total_agents,
    map_sim,
    map_sim_valid,
    viz=False,
    viz_maps=0,
    output_dir=None,
):
    """Run batched discrete PPO-family rollouts (ppo, conditioned*, ppo_nogoal)."""
    import pufferlib.pytorch
    from pufferlib.models import LSTMWrapper
    from pufferlib.ocean.torch import Drive as DrivePolicy
    from pufferlib.ocean.torch import DriveConditioned as DriveConditionedPolicy
    from pufferlib.ocean.torch import DriveNoGoal as DriveNoGoalPolicy
    from pufferlib.planning.policy import _make_drive_space_proxy

    if planner_type in _CONDITIONED_PLANNERS:
        policy_cls = DriveConditionedPolicy
        reward_conditioning = True
        missing_label = "Conditioned"
        loaded_label = "Conditioned PPO"
    elif planner_type == "ppo_nogoal":
        policy_cls = DriveNoGoalPolicy
        reward_conditioning = False
        missing_label = "PPO NoGoal"
        loaded_label = "PPO NoGoal"
    else:
        policy_cls = DrivePolicy
        reward_conditioning = False
        missing_label = "PPO"
        loaded_label = "PPO"

    from pufferlib.hardware import resolve_batch_size, resolve_device

    ppo_device_str = resolve_device(type_cfg.get("device", "auto"), workload="ppo_inference")
    ppo_device = torch.device(ppo_device_str)
    ppo_batch_size = resolve_batch_size(
        type_cfg.get("batch_size", "auto"),
        workload="ppo_inference",
        device=ppo_device_str,
    )
    weights_path = str(type_cfg.get("weights_path", ""))
    hidden_size = 256

    # Discrete action mapping (7 accel × 13 steer = 91 actions)
    accel_vals = np.array([-4.0, -2.67, -1.33, 0.0, 1.33, 2.67, 4.0], dtype=np.float32)
    steer_vals = np.linspace(-1.0, 1.0, 13, dtype=np.float32)
    num_steer = len(steer_vals)

    # Build policy with lightweight space proxy (avoids loading 100 maps)
    proxy_kwargs = {"action_type": "discrete"}
    if reward_conditioning:
        proxy_kwargs["reward_conditioning"] = True
    policy_env = _make_drive_space_proxy(env, **proxy_kwargs)
    base_policy = policy_cls(policy_env, input_size=64, hidden_size=hidden_size)
    policy = LSTMWrapper(
        policy_env,
        base_policy,
        input_size=hidden_size,
        hidden_size=hidden_size,
    ).to(ppo_device)
    policy.eval()

    # Load weights (Safetensors with legacy .pt fallback)
    from pufferlib.checkpoints import load_weights_state_dict

    new_sd = load_weights_state_dict(weights_path, device=ppo_device)
    result = policy.load_state_dict(new_sd, strict=False)
    if result.missing_keys:
        log.warning("%s missing keys: %s", missing_label, result.missing_keys)
    log.info("Loaded %s weights from %s", loaded_label, weights_path)

    state_bufs = _alloc_state_bufs(env.num_agents)
    accel_norm = accel_vals / np.max(np.abs(accel_vals))
    ppo_temperature = float(type_cfg.get("temperature", 1.0))

    from pufferlib.evaluation._wavefront_adapters import scoped_wavefront_torch_threads
    from pufferlib.ocean.drive import binding as _drive_binding
    from pufferlib.ocean.drive.drive import Drive as _DriveCls

    env_rf = int(getattr(env, "resample_frequency", 0) or 0)
    use_staged = (
        hasattr(env, "c_envs")
        and env.c_envs is not None
        and hasattr(_drive_binding, "vec_wosac_record_and_step")
        and hasattr(_drive_binding, "vec_wosac_commit_rollout")
        and map_sim["x"].flags.c_contiguous
        and map_sim["x"].shape[0] == getattr(env, "num_agents", total_agents)
        and type(env).step is _DriveCls.step
        and not getattr(env, "placeholder_agents", False)
        and (env_rf <= 0 or env_rf >= sim_steps)
    )
    commit_nw = int(getattr(env, "num_workers", 1))
    if use_staged:
        stage_x, stage_y, stage_z, stage_h = _alloc_stage_arrays(sim_steps, total_agents)
        cont_actions_buf = np.empty((total_agents, 2), dtype=np.float32)

    is_cuda = ppo_device.type == "cuda"
    multi_chunk = total_agents > ppo_batch_size
    n_pin_slots = 2 if multi_chunk else 1
    ob_dev_buf = None
    ob_pin_bufs = None
    ob_pin_nps = None
    ob_pin_events = None
    ob_pin_used = [False] * n_pin_slots
    ob_pin_slot = 0

    def _to_policy_device(obs_slice: np.ndarray) -> torch.Tensor:
        nonlocal ob_dev_buf, ob_pin_bufs, ob_pin_nps, ob_pin_events, ob_pin_used, ob_pin_slot
        if not is_cuda:
            if (
                isinstance(obs_slice, np.ndarray)
                and obs_slice.dtype == np.float32
                and obs_slice.flags.c_contiguous
            ):
                return torch.from_numpy(obs_slice)
            return torch.as_tensor(obs_slice, dtype=torch.float32)

        if isinstance(obs_slice, np.ndarray) and obs_slice.ndim == 2:
            n_rows, feat_dim = obs_slice.shape
            max_rows = min(total_agents, ppo_batch_size)
            if ob_dev_buf is None or ob_dev_buf.shape != (max_rows, feat_dim):
                if ob_pin_events is not None:
                    for s_idx, ev in enumerate(ob_pin_events):
                        if ob_pin_used[s_idx]:
                            ev.synchronize()
                            ob_pin_used[s_idx] = False
                ob_dev_buf = torch.empty((max_rows, feat_dim), dtype=torch.float32, device=ppo_device)
                try:
                    ob_pin_bufs = [
                        torch.empty((max_rows, feat_dim), dtype=torch.float32, pin_memory=True)
                        for _ in range(n_pin_slots)
                    ]
                    ob_pin_nps = [b.numpy() for b in ob_pin_bufs]
                    ob_pin_events = [torch.cuda.Event() for _ in range(n_pin_slots)]
                    ob_pin_used = [False] * n_pin_slots
                    ob_pin_slot = 0
                except Exception:
                    ob_pin_bufs = None
                    ob_pin_nps = None
                    ob_pin_events = None
            if ob_pin_bufs is not None and n_rows <= ob_dev_buf.shape[0]:
                slot = ob_pin_slot
                if multi_chunk:
                    ob_pin_slot = (slot + 1) % n_pin_slots
                if ob_pin_events is not None and ob_pin_used[slot]:
                    ob_pin_events[slot].synchronize()
                    ob_pin_used[slot] = False
                ob_pin_nps[slot][:n_rows] = obs_slice
                dst = ob_dev_buf[:n_rows]
                dst.copy_(ob_pin_bufs[slot][:n_rows], non_blocking=True)
                if ob_pin_events is not None:
                    ob_pin_events[slot].record(torch.cuda.current_stream(dst.device))
                    ob_pin_used[slot] = True
                return dst
            if n_rows <= ob_dev_buf.shape[0]:
                src = (
                    torch.from_numpy(obs_slice)
                    if (obs_slice.dtype == np.float32 and obs_slice.flags.c_contiguous)
                    else torch.as_tensor(obs_slice, dtype=torch.float32)
                )
                dst = ob_dev_buf[:n_rows]
                dst.copy_(src)
                return dst
        return torch.as_tensor(obs_slice).float().to(ppo_device)

    info_logging = log.isEnabledFor(logging.INFO)
    thread_ctx = (
        scoped_wavefront_torch_threads(commit_nw)
        if not is_cuda
        else contextlib.nullcontext()
    )
    with thread_ctx:
        for rollout_idx in range(num_rollouts):
            obs, _ = env.reset()
            lstm_state = {
                "lstm_h": torch.zeros(total_agents, hidden_size, device=ppo_device),
                "lstm_c": torch.zeros(total_agents, hidden_size, device=ppo_device),
            }
            t_rollout = time.perf_counter()

            for step_idx in range(sim_steps):
                if not use_staged:
                    _record_state_step(env, state_bufs, map_sim, rollout_idx, step_idx, total_agents)

                with torch.inference_mode():
                    if total_agents <= ppo_batch_size:
                        ob_tensor = _to_policy_device(obs[:total_agents])
                        logits, _ = policy.forward_eval(ob_tensor, lstm_state)
                    else:
                        chunk_logits_list = []
                        for a0 in range(0, total_agents, ppo_batch_size):
                            a1 = min(a0 + ppo_batch_size, total_agents)
                            ob_chunk = _to_policy_device(obs[a0:a1])
                            chunk_state = {
                                "lstm_h": lstm_state["lstm_h"][a0:a1],
                                "lstm_c": lstm_state["lstm_c"][a0:a1],
                            }
                            c_logits, _ = policy.forward_eval(ob_chunk, chunk_state)
                            lstm_state["lstm_h"][a0:a1] = chunk_state["lstm_h"]
                            lstm_state["lstm_c"][a0:a1] = chunk_state["lstm_c"]
                            chunk_logits_list.append(c_logits)
                        if isinstance(chunk_logits_list[0], torch.Tensor):
                            logits = torch.cat(chunk_logits_list, dim=0)
                        else:
                            n_heads = len(chunk_logits_list[0])
                            logits = [
                                torch.cat([c[h] for c in chunk_logits_list], dim=0)
                                for h in range(n_heads)
                            ]
                    if ppo_temperature != 1.0:
                        if isinstance(logits, torch.Tensor):
                            logits = logits / ppo_temperature
                        elif isinstance(logits, (list, tuple)):
                            logits = [head / ppo_temperature for head in logits]
                    action = pufferlib.pytorch.sample_logits_action_only(logits)

                # Convert discrete action index → continuous (accel, steer)
                flat_idx = action.cpu().numpy().reshape(-1)[:total_agents]
                accel_idx = flat_idx // num_steer
                steer_idx = flat_idx % num_steer
                if use_staged:
                    cont_actions_buf[:, 0] = accel_norm[accel_idx]
                    cont_actions_buf[:, 1] = steer_vals[steer_idx]
                    id_buf = state_bufs["id"] if (rollout_idx == 0 and step_idx == 0) else None
                    _drive_binding.vec_wosac_record_and_step(
                        env.c_envs,
                        cont_actions_buf,
                        int(step_idx),
                        stage_x,
                        stage_y,
                        stage_z,
                        stage_h,
                        id_buf,
                    )
                    _step_env_tick(env, env_rf)
                    obs = env.observations
                    if id_buf is not None:
                        map_sim["id"][:] = id_buf[:total_agents, None, None]
                else:
                    accel = accel_norm[accel_idx]
                    steer = steer_vals[steer_idx]
                    cont_actions = np.stack([accel, steer], axis=-1).astype(np.float32)
                    obs, _, _, _, _ = env.step(cont_actions[:total_agents])

                if viz and viz_maps > 0:
                    _render_viz_step(env, step_idx, rollout_idx, sim_steps, viz_maps, output_dir)

                if info_logging:
                    elapsed = time.perf_counter() - t_rollout
                    avg_step = elapsed / (step_idx + 1)
                    eta = avg_step * (sim_steps - step_idx - 1)
                    log.info(
                        "  Rollout %d/%d  Step %d/%d  (%.1fs elapsed, ETA %.0fs)",
                        rollout_idx + 1,
                        num_rollouts,
                        step_idx + 1,
                        sim_steps,
                        elapsed,
                        eta,
                    )

            if use_staged:
                _drive_binding.vec_wosac_commit_rollout(
                    stage_x,
                    stage_y,
                    stage_z,
                    stage_h,
                    int(rollout_idx),
                    map_sim["x"],
                    map_sim["y"],
                    map_sim["z"],
                    map_sim["heading"],
                    map_sim_valid,
                    commit_nw,
                )
            else:
                # Detect removed agents (x=-10000 means removed/invalid)
                map_sim_valid[:, rollout_idx, :] = _detect_sim_valid(map_sim["x"][:, rollout_idx, :])

            if viz and viz_maps > 0:
                _save_rollout_gifs(output_dir, rollout_idx, viz_maps, env.num_envs)

    del policy


def _evaluate_batch(env, planner_type, type_cfg, action_config,
                    num_rollouts, sim_steps, episode_length,
                    smart_model=None, smart_codebooks=None,
                    viz=False, viz_maps=0, output_dir=None):
    """Run rollouts for ALL maps in a batched Drive env.

    The Drive env contains num_envs maps simultaneously. Each map's agents
    are at env.agent_offsets[i]:env.agent_offsets[i+1].

    Returns (gt, sim, sim_valid, agent_state, road_edges) for all maps combined.
    """
    use_c_native_fast = (
        planner_type in ("idm", "constant_velocity")
        and not (viz and viz_maps > 0)
        and hasattr(env, "c_envs")
    )
    if use_c_native_fast:
        from pufferlib.ocean.drive import binding

        has_skip_obs = hasattr(binding, "vec_set_skip_observations")
        has_skip_met = (
            hasattr(binding, "vec_set_skip_metrics")
            and getattr(env, "collision_behavior", 1) == 0
            and getattr(env, "offroad_behavior", 1) == 0
            and getattr(env, "goal_behavior", 0) == 3
            and not getattr(env, "reward_conditioning", 0)
        )
        if has_skip_obs:
            binding.vec_set_skip_observations(env.c_envs, 1)
        if has_skip_met:
            binding.vec_set_skip_metrics(env.c_envs, 1)
        try:
            obs, _ = env.reset()
        finally:
            if has_skip_met:
                binding.vec_set_skip_metrics(env.c_envs, 0)
            if has_skip_obs:
                binding.vec_set_skip_observations(env.c_envs, 0)
    else:
        obs, _ = env.reset()
    total_agents = env.num_agents

    gt = env.get_ground_truth_trajectories()
    agent_state = env.get_global_agent_state()
    road_edges = env.get_road_edge_polylines()

    if planner_type == "random":
        map_sim, map_sim_valid = _generate_random_trajectories(gt, num_rollouts, sim_steps)
    elif use_c_native_fast:
        # Fast C-native multi-rollout stepping: allocate compact (N, 1, S) buffers for
        # deterministic rollouts (returned as zero-copy broadcast views to avoid multi-GB
        # memcpy & page-fault storms), skip unused obs/metrics, and record directly in C.
        from pufferlib.ocean.drive import binding

        is_det = (
            getattr(env, "goal_behavior", 0) != 5
            and not (getattr(env, "reward_conditioning", 0) and not getattr(env, "creward_deterministic", False))
        )
        buf_R = 1 if (is_det and num_rollouts > 1) else num_rollouts
        map_sim_buf = {
            "x": np.empty((total_agents, buf_R, sim_steps), dtype=np.float32),
            "y": np.empty((total_agents, buf_R, sim_steps), dtype=np.float32),
            "z": np.empty((total_agents, buf_R, sim_steps), dtype=np.float32),
            "heading": np.empty((total_agents, buf_R, sim_steps), dtype=np.float32),
            "id": np.empty((total_agents, buf_R, sim_steps), dtype=np.int32),
        }
        valid_buf = np.empty((total_agents, buf_R, sim_steps), dtype=bool)
        mv_mode = 1 if planner_type == "idm" else 0
        tv = float(type_cfg.get("target_velocity", 15.0))
        binding.vec_rollout_c_native(
            env.c_envs,
            int(sim_steps),
            int(buf_R),
            mv_mode,
            tv,
            1.0,
            1.5,
            1.0,
            2.0,
            0,
            map_sim_buf["x"],
            map_sim_buf["y"],
            map_sim_buf["z"],
            map_sim_buf["heading"],
            map_sim_buf["id"],
            min(int(getattr(env, "num_workers", 1)), 32),
            valid_buf,
        )
        env.tick = sim_steps
        if buf_R != num_rollouts:
            target_shape = (total_agents, num_rollouts, sim_steps)
            map_sim = {k: np.broadcast_to(v, target_shape) for k, v in map_sim_buf.items()}
            map_sim_valid = np.broadcast_to(valid_buf, target_shape)
        else:
            map_sim = map_sim_buf
            map_sim_valid = valid_buf
    else:
        map_sim = _alloc_sim_dicts(total_agents, num_rollouts, sim_steps, with_id=True)
        map_sim_valid = np.ones((total_agents, num_rollouts, sim_steps), dtype=bool)

        saved_report_interval = getattr(env, "report_interval", 1)
        saved_skip_metrics = int(getattr(env, "skip_metrics", 0))
        enabled_skip_metrics = False
        if _wosac_skip_metrics_safe(env):
            from pufferlib.ocean.drive import binding as _drive_binding

            if hasattr(_drive_binding, "vec_set_skip_metrics"):
                _drive_binding.vec_set_skip_metrics(env.c_envs, 2)
                enabled_skip_metrics = True
        if hasattr(env, "report_interval"):
            env.report_interval = 0

        try:
            if planner_type == "smart":
                # Batched SMART inference: one forward pass for all maps
                from pufferlib.hardware import resolve_batch_size, resolve_device
                from pufferlib.planning.smart import BatchSMARTController, SMARTConfig, SMARTPlanner
                ac_lb, ac_ub = action_config.bounds

                smart_device_str = resolve_device(type_cfg.get("device", "auto"), workload="smart_inference")
                smart_cfg = SMARTConfig(
                    weights_path=str(type_cfg.get("weights_path", "")),
                    device=smart_device_str,
                    temperature=float(type_cfg.get("temperature", 1.0)),
                    greedy=bool(type_cfg.get("greedy", False)),
                    repredict_interval=int(type_cfg.get("repredict_interval", 1)),
                )

                planners = []
                for i in range(env.num_envs):
                    planner = SMARTPlanner(
                        env=env, agent_idx=0, action_lb=ac_lb, action_ub=ac_ub,
                        config=smart_cfg, model=smart_model,
                        motion_codebook_data=smart_codebooks[0] if smart_codebooks else None,
                        map_codebook=smart_codebooks[1] if smart_codebooks else None,
                        map_env_index=i,
                    )
                    planners.append(planner)

                _first_p = (
                    next(smart_model.parameters(), None)
                    if hasattr(smart_model, "parameters")
                    else None
                )
                if _first_p is None and hasattr(smart_model, "buffers"):
                    _first_p = next(smart_model.buffers(), None)
                model_dev = _first_p.device if _first_p is not None else torch.device("cpu")
                smart_chunk = resolve_batch_size(
                    type_cfg.get("batch_size", "auto"),
                    workload="smart_inference",
                    device=str(model_dev),
                )
                batch_ctrl = BatchSMARTController(
                    planners=planners,
                    model=smart_model,
                    device=model_dev,
                    greedy=smart_cfg.greedy,
                    temperature=smart_cfg.temperature,
                    inference_chunk_size=smart_chunk,
                )

                _run_stepped_rollouts(
                    env, num_rollouts, sim_steps, total_agents, map_sim, map_sim_valid,
                    batch_ctrl.reset, lambda step_idx, obs: batch_ctrl.step(step_idx, env, obs),
                    viz=viz, viz_maps=viz_maps, output_dir=output_dir,
                    viz_planners=planners, log_progress=True,
                )

                del batch_ctrl, planners

            elif planner_type in _PPO_FAMILY_PLANNERS:
                _run_ppo_family_rollouts(
                    env,
                    planner_type,
                    type_cfg,
                    num_rollouts,
                    sim_steps,
                    total_agents,
                    map_sim,
                    map_sim_valid,
                    viz=viz,
                    viz_maps=viz_maps,
                    output_dir=output_dir,
                )

            else:
                # Sequential path for other planners (pdm, viz-enabled idm/cv, etc.)
                step_fns = []
                for i in range(env.num_envs):
                    n_agents = env.agent_offsets[i + 1] - env.agent_offsets[i]
                    step_fns.append(_create_all_agent_planner(
                        planner_type, type_cfg, env, n_agents, action_config, episode_length,
                        smart_model=smart_model, smart_codebooks=smart_codebooks,
                        map_env_index=i,
                    ))

                def _seq_reset():
                    for fn in step_fns:
                        fn.reset()

                def _seq_step(step_idx, obs):
                    actions = np.zeros((total_agents, 2), dtype=np.float32)
                    for i, fn in enumerate(step_fns):
                        cur, nxt = env.agent_offsets[i], env.agent_offsets[i + 1]
                        n_agents = nxt - cur
                        map_obs = np.atleast_2d(obs[cur:nxt] if hasattr(obs, "__getitem__") else obs)
                        map_actions = np.atleast_2d(fn(step_idx, map_obs))
                        actions[cur:cur + min(map_actions.shape[0], n_agents)] = map_actions[:n_agents]
                    return actions

                _run_stepped_rollouts(
                    env, num_rollouts, sim_steps, total_agents, map_sim, map_sim_valid,
                    _seq_reset, _seq_step, viz=viz, viz_maps=viz_maps, output_dir=output_dir,
                )

                for fn in step_fns:
                    del fn
        finally:
            if hasattr(env, "report_interval"):
                env.report_interval = saved_report_interval
            if enabled_skip_metrics:
                from pufferlib.ocean.drive import binding as _drive_binding

                _drive_binding.vec_set_skip_metrics(env.c_envs, saved_skip_metrics)

    return gt, map_sim, map_sim_valid, agent_state, road_edges


def collect_custom_policy_rollouts(
    env,
    policy_fn,
    num_rollouts: int = 32,
    sim_steps: int = 81,
    *,
    requires_observations: bool | None = None,
    disambiguate_scenario_ids: bool = True,
):
    """Collect multi-rollout WOSAC trajectories for an external custom policy.

    Automatically accelerates all non-policy simulator work using parallel C
    ``vec_step`` / ``vec_reset`` threads, ``skip_metrics=2`` (keeps GOAL_REMOVE),
    disabled ``vec_log`` (``report_interval=0``), parallel direct C trajectory
    recording (``vec_record_global_agent_state_step``), and optional
    ``skip_observations=True`` when ``requires_observations=False``.

    Args:
        env: Batched ``Drive`` environment (with ``control_mode="control_wosac"``).
        policy_fn: Callable ``(step_idx, env, obs) -> actions`` returning an array
            of shape ``(env.num_agents, 2)`` (continuous) or ``(env.num_agents,)`` (discrete).
            If ``policy_fn`` has a ``.reset()`` method, it is called before each rollout.
        num_rollouts: Number of WOSAC rollouts (default 32).
        sim_steps: Number of recorded timesteps per rollout (default 81).
        requires_observations: Override whether Drive computes RL observations. If None,
            defaults to ``bool(getattr(policy_fn, "requires_observations", True))``.

    Returns:
        Tuple ``(gt, map_sim, map_sim_valid, agent_state, road_edges)`` ready for
        ``WOSACEvaluator.compute_metrics(...)``.
    """
    from pufferlib.ocean.drive import binding

    if requires_observations is None:
        requires_observations = bool(getattr(policy_fn, "requires_observations", True))

    saved_report_interval = getattr(env, "report_interval", 1)
    saved_skip_obs = bool(getattr(env, "skip_observations", False))
    saved_skip_metrics = int(getattr(env, "skip_metrics", 0))
    enabled_skip_metrics = False
    toggled_skip_obs = False

    if _wosac_skip_metrics_safe(env) and hasattr(binding, "vec_set_skip_metrics"):
        binding.vec_set_skip_metrics(env.c_envs, 2)
        enabled_skip_metrics = True
    if not requires_observations and hasattr(env, "c_envs") and not saved_skip_obs:
        binding.vec_set_skip_observations(env.c_envs, 1)
        toggled_skip_obs = True
    if hasattr(env, "report_interval"):
        env.report_interval = 0

    try:
        from pufferlib.ocean.drive.drive import Drive as _DriveCls

        obs, _ = env.reset()
        total_agents = env.num_agents
        gt = env.get_ground_truth_trajectories()
        agent_state = env.get_global_agent_state()
        road_edges = env.get_road_edge_polylines()

        can_stage = (
            hasattr(env, "c_envs")
            and env.c_envs is not None
            and hasattr(binding, "vec_wosac_record_and_step")
            and hasattr(binding, "vec_wosac_record_stage_step")
            and hasattr(binding, "vec_wosac_commit_rollout")
            and total_agents == getattr(env, "num_agents", total_agents)
        )
        env_rf = int(getattr(env, "resample_frequency", 0) or 0)
        can_fused_step = (
            can_stage
            and type(env).step is _DriveCls.step
            and not getattr(env, "placeholder_agents", False)
            and (env_rf <= 0 or env_rf >= sim_steps)
        )

        map_sim = _alloc_sim_dicts(total_agents, num_rollouts, sim_steps, with_id=not can_stage)
        map_sim_valid = (
            np.empty((total_agents, num_rollouts, sim_steps), dtype=bool)
            if can_stage
            else np.ones((total_agents, num_rollouts, sim_steps), dtype=bool)
        )
        reset_cb = getattr(policy_fn, "reset", None)

        if can_stage:
            from pufferlib.evaluation._wavefront_adapters import scoped_wavefront_torch_threads

            stage_x, stage_y, stage_z, stage_h = _alloc_stage_arrays(sim_steps, total_agents)
            id_1d = np.empty(total_agents, dtype=np.int32)
            commit_nw = int(getattr(env, "num_workers", 1))
            is_cont = bool(getattr(env, "_action_type_flag", 1) == 1)

            with scoped_wavefront_torch_threads(commit_nw):
                for rollout_idx in range(num_rollouts):
                    if rollout_idx > 0:
                        obs, _ = env.reset()
                    if callable(reset_cb):
                        reset_cb()

                    for step_idx in range(sim_steps):
                        id_buf = id_1d if (rollout_idx == 0 and step_idx == 0) else None
                        if can_fused_step:
                            actions = policy_fn(step_idx, env, None if not requires_observations else obs)
                            act_arr = None
                            if isinstance(actions, np.ndarray) and actions.flags.c_contiguous:
                                if (
                                    is_cont
                                    and actions.dtype == np.float32
                                    and actions.ndim == 2
                                    and actions.shape[0] == total_agents
                                    and actions.shape[1] == 2
                                ):
                                    act_arr = actions
                                elif (
                                    not is_cont
                                    and actions.dtype in (np.int32, np.int64)
                                    and actions.ndim == 1
                                    and actions.shape[0] == total_agents
                                ):
                                    act_arr = actions
                            if act_arr is None:
                                env.actions[:] = actions
                            binding.vec_wosac_record_and_step(
                                env.c_envs,
                                act_arr,
                                int(step_idx),
                                stage_x,
                                stage_y,
                                stage_z,
                                stage_h,
                                id_buf,
                            )
                            _step_env_tick(env, env_rf)
                            obs = env.observations
                        else:
                            binding.vec_wosac_record_stage_step(
                                env.c_envs,
                                int(step_idx),
                                stage_x,
                                stage_y,
                                stage_z,
                                stage_h,
                                id_buf,
                            )
                            actions = policy_fn(step_idx, env, None if not requires_observations else obs)
                            obs, _, _, _, _ = env.step(actions)
                        if id_buf is not None:
                            map_sim["id"] = _alloc_and_fill_sim_id(id_1d, num_rollouts, sim_steps, commit_nw)

                    binding.vec_wosac_commit_rollout(
                        stage_x,
                        stage_y,
                        stage_z,
                        stage_h,
                        int(rollout_idx),
                        map_sim["x"],
                        map_sim["y"],
                        map_sim["z"],
                        map_sim["heading"],
                        map_sim_valid,
                        commit_nw,
                    )
            if map_sim["id"] is None:
                map_sim["id"] = np.zeros((total_agents, num_rollouts, sim_steps), dtype=np.int32)
        else:
            from pufferlib.evaluation._wavefront_adapters import scoped_wavefront_torch_threads

            state_bufs = _alloc_state_bufs(total_agents)
            with scoped_wavefront_torch_threads(int(getattr(env, "num_workers", 1))):
                for rollout_idx in range(num_rollouts):
                    if rollout_idx > 0:
                        obs, _ = env.reset()
                    if callable(reset_cb):
                        reset_cb()

                    for step_idx in range(sim_steps):
                        _record_state_step(env, state_bufs, map_sim, rollout_idx, step_idx, total_agents)
                        actions = policy_fn(step_idx, env, None if not requires_observations else obs)
                        obs, _, _, _, _ = env.step(actions)

                    map_sim_valid[:, rollout_idx, :] = _detect_sim_valid(map_sim["x"][:, rollout_idx, :])

        if disambiguate_scenario_ids:
            disambiguate_duplicate_scenario_ids(env, gt, road_edges)

        return gt, map_sim, map_sim_valid, agent_state, road_edges
    finally:
        if hasattr(env, "report_interval"):
            env.report_interval = saved_report_interval
        if enabled_skip_metrics:
            binding.vec_set_skip_metrics(env.c_envs, saved_skip_metrics)
        if toggled_skip_obs:
            binding.vec_set_skip_observations(env.c_envs, 0)


# ---------------------------------------------------------------------------
# Ground-truth evaluation (sim = GT, sanity check)
# ---------------------------------------------------------------------------

def _evaluate_ground_truth(env, num_rollouts, sim_steps):
    """Use ground-truth trajectories as simulated — meta-score should be ~1.0."""
    obs, _ = env.reset()
    gt = env.get_ground_truth_trajectories()
    agent_state = env.get_global_agent_state()
    road_edges = env.get_road_edge_polylines()

    # Repeat GT across rollouts: (N, 1, T) → (N, num_rollouts, T)
    sim = {}
    for key in ("x", "y", "z", "heading"):
        sim[key] = np.repeat(gt[key], num_rollouts, axis=1)
    # id: (N, 1) → broadcast to (N, num_rollouts, sim_steps)
    id_expanded = np.broadcast_to(gt["id"][:, :, np.newaxis],
                                  (gt["id"].shape[0], num_rollouts, sim_steps)).copy()
    sim["id"] = id_expanded

    total_agents = gt["x"].shape[0]
    sim_valid = np.ones((total_agents, num_rollouts, sim_steps), dtype=bool)

    return gt, sim, sim_valid, agent_state, road_edges


# ---------------------------------------------------------------------------
# Open-loop SMART evaluation (single-shot prediction, no simulator stepping)
# ---------------------------------------------------------------------------

def _evaluate_open_loop(env, planner_type, type_cfg, action_config,
                        num_rollouts, sim_steps, episode_length,
                        smart_model, smart_codebooks):
    """Generate trajectories via single-shot SMART prediction — no env.step().

    Uses dataset.py (WaymoBinaryDataset) for data preparation to match the
    training pipeline exactly (SDC centering, vehicles only, full GT).
    Predictions are mapped back to env agents by matching initial positions.
    """
    if planner_type != "smart":
        raise ValueError(f"open_loop eval_mode only supports planner.type=smart, got '{planner_type}'")

    # env.reset() does not need RL observations in open-loop evaluation
    from pufferlib.ocean.drive import binding as _drive_binding

    saved_skip_obs = bool(getattr(env, "skip_observations", False))
    saved_skip_met = int(getattr(env, "skip_metrics", 0))
    toggled_obs = False
    toggled_met = False
    if hasattr(env, "c_envs") and env.c_envs is not None:
        if not saved_skip_obs and hasattr(_drive_binding, "vec_set_skip_observations"):
            _drive_binding.vec_set_skip_observations(env.c_envs, 1)
            toggled_obs = True
        if _wosac_skip_metrics_safe(env) and hasattr(_drive_binding, "vec_set_skip_metrics"):
            _drive_binding.vec_set_skip_metrics(env.c_envs, 2)
            toggled_met = True
    try:
        obs, _ = env.reset()
    finally:
        if toggled_met:
            _drive_binding.vec_set_skip_metrics(env.c_envs, saved_skip_met)
        if toggled_obs:
            _drive_binding.vec_set_skip_observations(env.c_envs, 0)

    total_agents = env.num_agents
    gt = env.get_ground_truth_trajectories()
    agent_state = env.get_global_agent_state()
    road_edges = env.get_road_edge_polylines()

    from pufferlib.hardware import conservative_cpu_workers

    io_nw = max(1, int(getattr(env, "num_workers", 1)))
    if io_nw <= 1 and total_agents >= 1024:
        io_nw = conservative_cpu_workers(max_workers=32)

    try:
        import pufferlib._C  # noqa: F401
        scatter_op = getattr(torch.ops.pufferlib, "wosac_open_loop_scatter_mt_cpu", None)
        init_hist_op = getattr(torch.ops.pufferlib, "wosac_open_loop_init_hist_mt_cpu", None)
        zero_f32_op = getattr(torch.ops.pufferlib, "wosac_zero_f32_mt_cpu", None)
    except ImportError:
        scatter_op = None
        init_hist_op = None
        zero_f32_op = None

    sim = {
        "x": np.empty((total_agents, num_rollouts, sim_steps), dtype=np.float32),
        "y": np.empty((total_agents, num_rollouts, sim_steps), dtype=np.float32),
        "z": np.empty((total_agents, num_rollouts, sim_steps), dtype=np.float32),
        "heading": np.empty((total_agents, num_rollouts, sim_steps), dtype=np.float32),
        "id": _alloc_and_fill_sim_id(gt["id"], num_rollouts, sim_steps, io_nw),
    }
    sim_valid = np.ones((total_agents, num_rollouts, sim_steps), dtype=bool)

    num_hist = 11
    pred_steps = max(0, min(80, sim_steps - num_hist))
    first_param = next(smart_model.parameters(), None) if hasattr(smart_model, "parameters") else None
    if first_param is None and hasattr(smart_model, "buffers"):
        first_param = next(smart_model.buffers(), None)
    model_device = first_param.device if first_param is not None else torch.device("cpu")
    greedy = bool(type_cfg.get("greedy", False))
    temperature = float(type_cfg.get("temperature", 1.0))

    # Load scenarios via dataset.py parallel C++ batch pipeline (same pipeline as training)
    from pufferlib.prediction.dataset import WaymoBinaryDataset, read_binary_scenario
    from scipy.spatial import cKDTree

    dataset = WaymoBinaryDataset(
        data_dir=env.data_root, split=env.split,
        num_historical_steps=11, num_future_steps=80, shift=5,
        max_agents=-1, max_files=env.num_envs,
    )
    if hasattr(env, "map_ids") and len(env.map_ids) == env.num_envs:
        exact_files = [
            os.path.join(env.data_root, env.split, f"map_{int(mid):06d}.bin")
            for mid in env.map_ids
        ]
        if all(os.path.isfile(fp) for fp in exact_files):
            dataset.file_list = exact_files
    log.info("Loaded %d scenarios via dataset.py pipeline", len(dataset))

    # Parallel batch load all scenarios once (avoids serial dataset[i] + duplicate .bin reads)
    if hasattr(dataset, "load_batch") and callable(dataset.load_batch):
        data_list = dataset.load_batch(list(range(env.num_envs)))
    else:
        data_list = [dataset[i] for i in range(env.num_envs)]

    # Pre-build vectorized global mapping: matched/unmatched env agents -> flat dataset agents
    matched_env_parts = []
    matched_ds_parts = []
    matched_center_parts = []
    unmatched_env_parts = []
    map_ds_ptr = [0]
    map_match_ptr = [0]
    ds_agent_offset = 0
    matched_count = 0

    for map_i in range(env.num_envs):
        cur = env.agent_offsets[map_i]
        nxt = env.agent_offsets[map_i + 1]
        n_env = nxt - cur
        ds_data = data_list[map_i]
        n_ds = int(ds_data["agent"]["num_nodes"])

        # Reuse center_pos computed during C++ Stage-1 when file matches env.map_ids[map_i]
        map_id = env.map_ids[map_i] if hasattr(env, "map_ids") else map_i
        expected_name = f"map_{map_id:06d}.bin"
        cached_cp = getattr(ds_data, "_center_pos", None)
        if cached_cp is not None and os.path.basename(str(dataset.file_list[map_i])) == expected_name:
            center_pos = np.asarray(cached_cp, dtype=np.float32)
        else:
            bin_path = os.path.join(env.data_root, env.split, expected_name)
            scenario = read_binary_scenario(bin_path)
            objects = scenario["objects"]
            sdc_track = scenario["sdc_track_index"]
            veh_orig_indices = [i for i, o in enumerate(objects) if o["type"] == 1]
            target_idx = (
                (sdc_track if sdc_track in veh_orig_indices else veh_orig_indices[0])
                if veh_orig_indices
                else (0 if objects else -1)
            )
            center_pos = np.zeros(2, dtype=np.float32)
            if target_idx >= 0 and len(objects[target_idx]["traj_x"]) > 0:
                sdc_obj = objects[target_idx]
                ref_idx = min(num_hist - 1, len(sdc_obj["traj_x"]) - 1)
                center_pos = np.array([sdc_obj["traj_x"][ref_idx], sdc_obj["traj_y"][ref_idx]], dtype=np.float32)

        if n_env > 0:
            env_ref_t = min(num_hist - 1, gt["x"].shape[2] - 1) if gt["x"].shape[2] > 0 else 0
            env_pos = np.stack(
                [gt["x"][cur:nxt, 0, env_ref_t], gt["y"][cur:nxt, 0, env_ref_t]], axis=-1
            ) if gt["x"].shape[2] > 0 else np.zeros((n_env, 2), dtype=np.float32)
            ds_pos = ds_data["agent"]["position"]
            if n_ds > 0 and ds_pos.shape[1] > 0:
                ds_ref_t = min(num_hist - 1, ds_pos.shape[1] - 1)
                ds_pos_world = ds_pos[:, ds_ref_t, :].numpy() + center_pos
                tree = cKDTree(ds_pos_world.astype(np.float64))
                dists, indices = tree.query(env_pos.astype(np.float64))
                matched = dists < 0.1
            else:
                matched = np.zeros(n_env, dtype=bool)
                indices = np.zeros(n_env, dtype=np.int64)

            env_idx_local = np.arange(cur, nxt, dtype=np.int64)
            m_pos = np.nonzero(matched)[0]
            if m_pos.size > 0:
                matched_env_parts.append(env_idx_local[m_pos])
                matched_ds_parts.append(indices[m_pos].astype(np.int64) + ds_agent_offset)
                matched_center_parts.append(np.broadcast_to(center_pos, (m_pos.size, 2)).copy())
                matched_count += int(m_pos.size)
            u_pos = np.nonzero(~matched)[0]
            if u_pos.size > 0:
                unmatched_env_parts.append(env_idx_local[u_pos])

        ds_agent_offset += n_ds
        map_ds_ptr.append(ds_agent_offset)
        map_match_ptr.append(matched_count)

    if matched_env_parts:
        flat_matched_env = np.concatenate(matched_env_parts)
        flat_matched_ds = np.concatenate(matched_ds_parts)
        flat_matched_cx = np.ascontiguousarray(np.concatenate(matched_center_parts, axis=0)[:, 0])
        flat_matched_cy = np.ascontiguousarray(np.concatenate(matched_center_parts, axis=0)[:, 1])
    else:
        flat_matched_env = np.empty(0, dtype=np.int64)
        flat_matched_ds = np.empty(0, dtype=np.int64)
        flat_matched_cx = np.empty(0, dtype=np.float32)
        flat_matched_cy = np.empty(0, dtype=np.float32)
    flat_unmatched_env = (
        np.concatenate(unmatched_env_parts) if unmatched_env_parts else np.empty(0, dtype=np.int64)
    )
    log.info("Matched %d/%d env agents to dataset vehicles", int(flat_matched_env.size), total_agents)

    # Pre-fill observed steps, sim["z"] zeros, and unmatched hold positions in ONE parallel pass
    sim_x_t = torch.from_numpy(sim["x"])
    sim_y_t = torch.from_numpy(sim["y"])
    sim_z_t = torch.from_numpy(sim["z"])
    sim_h_t = torch.from_numpy(sim["heading"])
    if init_hist_op is not None and total_agents > 0:
        unmatched_mask = np.zeros(total_agents, dtype=bool)
        if flat_unmatched_env.size > 0:
            unmatched_mask[flat_unmatched_env] = True
        init_hist_op(
            torch.from_numpy(np.ascontiguousarray(gt["x"], dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(gt["y"], dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(gt["z"], dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(gt["heading"], dtype=np.float32)),
            sim_x_t, sim_y_t, sim_z_t, sim_h_t,
            torch.from_numpy(unmatched_mask),
            int(num_hist), int(io_nw),
        )
    else:
        if zero_f32_op is not None and sim["z"].size > 0:
            zero_f32_op(sim_z_t, io_nw)
        else:
            sim["z"].fill(0.0)
        hist_fill = min(num_hist, sim_steps)
        for key in ("x", "y", "z", "heading"):
            sim[key][:, :, :hist_fill] = gt[key][:, 0:1, :hist_fill]
        if flat_unmatched_env.size > 0 and num_hist < sim_steps:
            sim["x"][flat_unmatched_env, :, num_hist:] = gt["x"][flat_unmatched_env, 0:1, num_hist - 1 : num_hist]
            sim["y"][flat_unmatched_env, :, num_hist:] = gt["y"][flat_unmatched_env, 0:1, num_hist - 1 : num_hist]
            sim["heading"][flat_unmatched_env, :, num_hist:] = gt["heading"][
                flat_unmatched_env, 0:1, num_hist - 1 : num_hist
            ]

    import time as _time

    from pufferlib.hardware import resolve_batch_size
    from pufferlib.prediction.smart.graph_data import Batch

    # Chunked batch inference using dataset.py data (VRAM-scaled under "auto", manual wins)
    CHUNK_SIZE = resolve_batch_size(
        type_cfg.get("batch_size", "auto"),
        workload="smart_inference",
        device=str(model_device),
    )

    # Pre-collate CPU chunks ONCE across multi-rollout loops; for single-rollout stream chunks
    # on-the-fly to avoid holding both uncollated graphs and collated batches in RAM simultaneously.
    n_scenarios = len(data_list)

    def _build_precollated_chunks(csize: int):
        out = []
        for c0 in range(0, len(data_list), csize):
            c1 = min(c0 + csize, len(data_list))
            chunk = data_list[c0:c1]
            batched = chunk[0] if len(chunk) == 1 else Batch.from_data_list(chunk)
            out.append((c0, c1, batched))
        return out

    is_cuda = model_device.type == "cuda"
    stream_single_rollout = (num_rollouts == 1)
    if stream_single_rollout:
        precollated_chunks = None
        cached_chunk_size = CHUNK_SIZE
    else:
        precollated_chunks = _build_precollated_chunks(CHUNK_SIZE)
        cached_chunk_size = CHUNK_SIZE
        # On CPU, CUDA OOM cannot occur so release uncollated graphs immediately to halve RAM
        if not is_cuda:
            data_list = None

    from pufferlib.prediction.smart.prediction_model import PredictionModel as _SmartPredModel
    clone_cpu_batch = (not is_cuda) and (type(smart_model) is not _SmartPredModel)

    fme_t = torch.from_numpy(flat_matched_env)
    fmd_t = torch.from_numpy(flat_matched_ds)
    fmcx_t = torch.from_numpy(flat_matched_cx)
    fmcy_t = torch.from_numpy(flat_matched_cy)

    def _scatter_chunk(c0_i: int, c1_i: int, pt_t: torch.Tensor, ph_t: torch.Tensor, r_idx: int) -> None:
        m0 = map_match_ptr[c0_i]
        m1 = map_match_ptr[c1_i]
        if m1 <= m0 or num_hist >= sim_steps:
            return
        ds_base = map_ds_ptr[c0_i]
        if scatter_op is not None:
            scatter_op(
                pt_t, ph_t,
                fme_t[m0:m1], fmd_t[m0:m1], fmcx_t[m0:m1], fmcy_t[m0:m1],
                sim_x_t, sim_y_t, sim_h_t,
                int(r_idx), int(num_hist), int(pred_steps), int(ds_base), int(io_nw),
            )
            return
        pt_np = pt_t.numpy()
        ph_np = ph_t.numpy()
        env_idx = flat_matched_env[m0:m1]
        ds_idx = flat_matched_ds[m0:m1] - ds_base
        cx_arr = flat_matched_cx[m0:m1]
        cy_arr = flat_matched_cy[m0:m1]
        ps = min(pred_steps, int(pt_np.shape[1]))
        if ps > 0:
            px = pt_np[ds_idx, :ps, 0] + cx_arr[:, np.newaxis]
            py = pt_np[ds_idx, :ps, 1] + cy_arr[:, np.newaxis]
            ph = ph_np[ds_idx, :ps]
            sim["x"][env_idx, r_idx, num_hist : num_hist + ps] = px
            sim["y"][env_idx, r_idx, num_hist : num_hist + ps] = py
            sim["heading"][env_idx, r_idx, num_hist : num_hist + ps] = ph
            filled = num_hist + ps
            if filled < sim_steps:
                sim["x"][env_idx, r_idx, filled:] = px[:, ps - 1 : ps]
                sim["y"][env_idx, r_idx, filled:] = py[:, ps - 1 : ps]
                sim["heading"][env_idx, r_idx, filled:] = ph[:, ps - 1 : ps]
        else:
            sim["x"][env_idx, r_idx, num_hist:] = 0.0
            sim["y"][env_idx, r_idx, num_hist:] = 0.0
            sim["heading"][env_idx, r_idx, num_hist:] = 0.0

    for rollout_idx in range(num_rollouts):
        _t_rollout = _time.perf_counter()

        if not stream_single_rollout and cached_chunk_size != CHUNK_SIZE and data_list is not None:
            precollated_chunks = _build_precollated_chunks(CHUNK_SIZE)
            cached_chunk_size = CHUNK_SIZE

        use_greedy = bool(greedy or rollout_idx == 0)
        is_last_rollout = (rollout_idx == num_rollouts - 1)

        def _infer_chunk_cpu(cpu_batch, *, clone_cpu: bool):
            batch_data = cpu_batch
            if is_cuda:
                if hasattr(cpu_batch, "copy_to"):
                    batch_data = cpu_batch.copy_to(model_device)
                elif callable(getattr(cpu_batch, "clone", None)):
                    batch_data = cpu_batch.clone().to(model_device)
                else:
                    batch_data = cpu_batch.to(model_device)
            elif clone_cpu and callable(getattr(cpu_batch, "clone", None)):
                batch_data = cpu_batch.clone()
            with torch.no_grad():
                result = smart_model.inference(batch_data, greedy=use_greedy, temperature=temperature)
            return result["pred_traj"].detach().cpu(), result["pred_head"].detach().cpu()

        def _next_oom_chunk(actual_chunk: int, exc: BaseException) -> int:
            if is_cuda and torch.cuda.is_initialized():
                torch.cuda.empty_cache()
            if not is_cuda or actual_chunk <= 1:
                raise exc
            nxt = max(1, actual_chunk // 2)
            nxt = (nxt // 8) * 8 if nxt >= 8 else nxt
            log.warning(
                "SMART open-loop CUDA OOM at chunk_size=%d (actual_chunk=%d); retrying with chunk_size=%d",
                CHUNK_SIZE, actual_chunk, nxt,
            )
            return nxt

        if stream_single_rollout:
            c0 = 0
            while c0 < n_scenarios:
                c1 = min(c0 + CHUNK_SIZE, n_scenarios)
                chunk = data_list[c0:c1]
                cpu_batch = chunk[0] if len(chunk) == 1 else Batch.from_data_list(chunk)
                try:
                    pt_cpu, ph_cpu = _infer_chunk_cpu(cpu_batch, clone_cpu=False)
                except torch.OutOfMemoryError as exc:
                    cpu_batch = None
                    CHUNK_SIZE = _next_oom_chunk(c1 - c0, exc)
                    continue
                _scatter_chunk(c0, c1, pt_cpu, ph_cpu, rollout_idx)
                cpu_batch = pt_cpu = ph_cpu = None
                c0 = c1
        else:
            ci = 0
            while ci < len(precollated_chunks):
                c0, c1, cpu_batch = precollated_chunks[ci]
                try:
                    pt_cpu, ph_cpu = _infer_chunk_cpu(cpu_batch, clone_cpu=(clone_cpu_batch and not is_last_rollout))
                except torch.OutOfMemoryError as exc:
                    CHUNK_SIZE = _next_oom_chunk(c1 - c0, exc)
                    precollated_chunks = precollated_chunks[:ci] + [
                        (tc0, min(tc0 + CHUNK_SIZE, len(data_list)),
                         data_list[tc0] if min(tc0 + CHUNK_SIZE, len(data_list)) - tc0 == 1
                         else Batch.from_data_list(data_list[tc0:min(tc0 + CHUNK_SIZE, len(data_list))]))
                        for tc0 in range(c0, len(data_list), CHUNK_SIZE)
                    ]
                    cached_chunk_size = -1
                    continue
                _scatter_chunk(c0, c1, pt_cpu, ph_cpu, rollout_idx)
                pt_cpu = ph_cpu = None
                ci += 1

        elapsed = _time.perf_counter() - _t_rollout
        log.info("  Rollout %d/%d  (%.1fs)", rollout_idx + 1, num_rollouts, elapsed)

    return gt, sim, sim_valid, agent_state, road_edges


def _warn_duplicate_scenario_ids(gt, num_envs: int) -> bool:
    """Warn if multiple loaded maps share identical scenario_id values (diagnostic only).

    Preserves upstream algo_exact WOSAC grouping semantics without mutating ``gt``.
    """
    if num_envs <= 1 or not isinstance(gt, dict) or "scenario_id" not in gt:
        return False
    sids = np.asarray(gt["scenario_id"]).reshape(-1)
    if sids.size == 0:
        return False
    unique_sids = np.unique(sids)
    if unique_sids.size < num_envs:
        log.warning(
            "Detected %d loaded maps sharing only %d unique scenario_id value(s) %s. "
            "Upstream WOSAC metrics group agents by np.unique(scenario_id), so unrelated maps "
            "will be merged into one scenario (causing O(N^2) interaction memory growth, e.g. "
            "on binaries whose scenario_id header is 0). Evaluate maps individually (--map-ids <id>) "
            "or regenerate binaries with unique per-map scenario_id values to avoid cross-map merging.",
            num_envs,
            int(unique_sids.size),
            unique_sids[:8].tolist(),
        )
        return True
    return False


def disambiguate_duplicate_scenario_ids(env, gt: dict, road_edges: dict) -> bool:
    """Reassign per-map scenario_ids when distinct loaded maps share colliding header IDs.

    Upstream ``pufferinter`` (``interactive1k``) binary maps store ``scenario_id = 0`` in
    every file header. Without disambiguation, ``WOSACEvaluator`` groups by
    ``np.unique(scenario_id)``, merging all loaded maps into one bogus scenario and
    triggering ``O(N^2)`` interaction memory growth (24 GiB OOM at ~50 maps in upstream).

    When loaded maps already carry distinct per-env ``scenario_id`` values (e.g.
    ``random1k``, ``training``, ``validation``), this function is a strict no-op and
    returns ``False``. Otherwise it assigns each sub-environment a unique deterministic
    ID (``env.map_ids[i]`` when unique, else ``i``) consistently across both ``gt`` and
    ``road_edges`` so batch evaluation matches single-map evaluation identically.
    """
    num_envs = int(getattr(env, "num_envs", 0))
    if num_envs <= 1 or not isinstance(gt, dict) or "scenario_id" not in gt:
        return False

    agent_offsets = getattr(env, "agent_offsets", None)
    if agent_offsets is None or len(agent_offsets) != num_envs + 1:
        _warn_duplicate_scenario_ids(gt, num_envs)
        return False

    gt_sids = np.asarray(gt["scenario_id"])
    gt_sids_1d = gt_sids.reshape(-1)
    if gt_sids_1d.size != int(agent_offsets[-1]):
        _warn_duplicate_scenario_ids(gt, num_envs)
        return False

    seen_sids: set[int] = set()
    has_collision = False
    for i in range(num_envs):
        a0 = int(agent_offsets[i])
        a1 = int(agent_offsets[i + 1])
        if a1 <= a0:
            continue
        env_sids = np.unique(gt_sids_1d[a0:a1])
        for sid in env_sids.tolist():
            sid_i = int(sid)
            if sid_i in seen_sids:
                has_collision = True
                break
            seen_sids.add(sid_i)
        if has_collision:
            break

    if not has_collision:
        return False

    if not isinstance(road_edges, dict) or "scenario_id" not in road_edges:
        _warn_duplicate_scenario_ids(gt, num_envs)
        return False
    get_re_counts = getattr(env, "get_road_edge_counts_per_env", None)
    if not callable(get_re_counts):
        _warn_duplicate_scenario_ids(gt, num_envs)
        return False

    re_counts = np.asarray(get_re_counts(), dtype=np.int64).reshape(-1)
    re_sids = np.asarray(road_edges["scenario_id"])
    re_sids_1d = re_sids.reshape(-1)
    if re_counts.size != num_envs or int(re_counts.sum()) != re_sids_1d.size:
        _warn_duplicate_scenario_ids(gt, num_envs)
        return False

    raw_map_ids = getattr(env, "map_ids", None)
    if (
        raw_map_ids is not None
        and len(raw_map_ids) == num_envs
        and len({int(m) for m in raw_map_ids}) == num_envs
    ):
        assigned_ids = [int(m) for m in raw_map_ids]
    else:
        assigned_ids = list(range(num_envs))

    new_gt_sids = np.array(gt_sids, copy=True)
    new_gt_1d = new_gt_sids.reshape(-1)
    new_re_sids = np.array(re_sids, copy=True)
    new_re_1d = new_re_sids.reshape(-1)

    re_off = 0
    for i in range(num_envs):
        sid_i = assigned_ids[i]
        a0 = int(agent_offsets[i])
        a1 = int(agent_offsets[i + 1])
        if a1 > a0:
            new_gt_1d[a0:a1] = sid_i
        re_n = int(re_counts[i])
        if re_n > 0:
            new_re_1d[re_off : re_off + re_n] = sid_i
            re_off += re_n

    gt["scenario_id"] = new_gt_sids
    road_edges["scenario_id"] = new_re_sids

    log.warning(
        "Disambiguated colliding header scenario_ids across %d loaded maps (only %d unique "
        "header value(s)) into unique per-map scenario_ids so unrelated maps are evaluated "
        "independently. Pass --realism.disambiguate-duplicate-scenario-ids False to preserve "
        "legacy upstream cross-map merging.",
        num_envs,
        int(np.unique(gt_sids_1d).size),
    )
    return True


def _compute_and_collect(evaluator, gt, sim, sim_valid, agent_state, road_edges, num_rollouts):
    """Apply sim_valid masking to GT, compute WOSAC metrics, return DataFrame."""
    n_excluded = None
    gt_val = gt["valid"]
    if (
        isinstance(gt_val, np.ndarray)
        and isinstance(sim_valid, np.ndarray)
        and gt_val.ndim == 3
        and sim_valid.ndim == 3
        and gt_val.shape[1] == 1
        and gt_val.flags.c_contiguous
        and gt_val.flags.writeable
    ):
        try:
            import pufferlib._C  # noqa: F401
            mask_op = getattr(torch.ops.pufferlib, "wosac_apply_sim_valid_mask_cpu", None)
        except ImportError:
            mask_op = None
        if mask_op is not None:
            # Zero-copy collapse when sim_valid is a deterministic broadcast view (stride[1] == 0);
            # unwrap writable base buffer when broadcast_to made a read-only view so torch.from_numpy emits 0 warnings.
            sv_eff = sim_valid[:, :1, :] if (sim_valid.shape[1] > 1 and sim_valid.strides[1] == 0) else sim_valid
            if not sv_eff.flags.writeable:
                base = sv_eff.base
                if (
                    isinstance(base, np.ndarray)
                    and base.shape == sv_eff.shape
                    and base.dtype == sv_eff.dtype
                    and base.flags.c_contiguous
                    and base.flags.writeable
                    and sv_eff.flags.c_contiguous
                    and sv_eff.__array_interface__["data"][0] == base.__array_interface__["data"][0]
                    and all(
                        s1 == s2
                        for sh, s1, s2 in zip(sv_eff.shape, sv_eff.strides, base.strides)
                        if sh > 1
                    )
                ):
                    sv_eff = base
                else:
                    sv_eff = np.array(sv_eff, copy=True, order="C")
            elif not sv_eff.flags.c_contiguous:
                sv_eff = np.ascontiguousarray(sv_eff)
            from pufferlib.hardware import resolve_wosac_metric_workers
            raw_nw = getattr(evaluator, "_raw_num_workers", 1)
            n_workers = resolve_wosac_metric_workers(
                raw_nw, num_maps=max(1, int(gt_val.shape[0])), num_rollouts=max(1, int(sv_eff.shape[1]))
            )
            n_excluded = int(
                mask_op(
                    torch.from_numpy(gt_val),
                    torch.from_numpy(sv_eff),
                    int(n_workers),
                )
            )
    if n_excluded is None:
        sim_valid_all = np.all(sim_valid, axis=1, keepdims=True)
        n_excluded = int(np.sum(gt["valid"].astype(bool) & ~sim_valid_all))
        gt["valid"] = gt["valid"] * sim_valid_all.astype(gt["valid"].dtype)
    if n_excluded > 0:
        log.info("Excluded %d agent-steps where sim agent was removed but GT was valid", n_excluded)

    if not (
        np.array_equal(sim["id"][:, 0:1, 0], gt["id"])
        and np.array_equal(sim["id"][:, -1:, -1], gt["id"])
    ):
        if sim["id"].flags.writeable:
            sim["id"][:] = gt["id"][..., np.newaxis]
        else:
            sim["id"] = _alloc_and_fill_sim_id(
                gt["id"], int(sim["id"].shape[1]), int(sim["id"].shape[2]),
                max(1, int(getattr(evaluator, "resolved_num_workers", 1))),
            )

    results = evaluator.compute_metrics(
        gt, sim,
        {"length": agent_state["length"], "width": agent_state["width"]},
        road_edges,
        aggregate_results=False,
    )
    return results


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def _extract_scenario_road_segments(road_edges: dict, scenario_id: int) -> list[tuple]:
    re_lengths = road_edges["lengths"]
    re_sids = road_edges["scenario_id"]
    re_x, re_y = road_edges["x"], road_edges["y"]
    segs = []
    pt_idx = 0
    for i, length in enumerate(re_lengths):
        if re_sids[i] == scenario_id:
            segs.append((re_x[pt_idx:pt_idx + length], re_y[pt_idx:pt_idx + length]))
        pt_idx += length
    return segs


def _visualize_scenarios(gt, sim, agent_state, road_edges, results_df,
                         output_dir, num_maps=5, num_rollouts_to_show=5):
    """Plot GT vs. simulated trajectories with road edges per scenario."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPolygon, Patch

    viz_dir = os.path.join(output_dir, "viz")
    os.makedirs(viz_dir, exist_ok=True)

    scenario_ids = gt["scenario_id"][:, 0]
    unique_scenarios = np.unique(scenario_ids)
    unique_scenarios = unique_scenarios[unique_scenarios >= 0][:num_maps]

    n_show = min(num_rollouts_to_show, sim["x"].shape[1])

    for scenario_id in unique_scenarios:
        agent_mask = scenario_ids == scenario_id
        n_agents = int(agent_mask.sum())
        ade_str = f" | ADE={results_df.loc[scenario_id, 'ade']:.1f}" if (results_df is not None and scenario_id in results_df.index) else ""

        fig, ax = plt.subplots(figsize=(14, 14))
        for rx, ry in _extract_scenario_road_segments(road_edges, scenario_id):
            ax.plot(rx, ry, "k-", linewidth=1, alpha=0.5)

        # 2) GT trajectories (green) and 3) Sim trajectories (blue)
        agent_indices = np.where(agent_mask)[0]
        gt_valid = gt["valid"][agent_mask, 0, :]  # (n_agents, sim_steps)

        for local_i, global_i in enumerate(agent_indices):
            valid = gt_valid[local_i].astype(bool)
            if not valid.any():
                continue

            # GT trajectory
            gx = gt["x"][global_i, 0, valid]
            gy = gt["y"][global_i, 0, valid]
            label_gt = "GT" if local_i == 0 else None
            ax.plot(gx, gy, "-", color="green", linewidth=2, alpha=0.7,
                    label=label_gt, zorder=10)
            ax.plot(gx[0], gy[0], "*", color="darkgreen", markersize=10, zorder=15)

            # Sim trajectories (multiple rollouts, only valid timesteps)
            for r in range(n_show):
                sx = sim["x"][global_i, r, valid]
                sy = sim["y"][global_i, r, valid]
                label_sim = "Prediction" if local_i == 0 and r == 0 else None
                ax.plot(sx, sy, "-", color="blue", linewidth=1, alpha=0.2,
                        label=label_sim, zorder=5)

            # Bounding box at start (GT)
            t0 = np.where(valid)[0][0]
            try:
                from pufferlib.ocean.benchmark.geometry_utils import get_2d_box_corners
                box = torch.as_tensor(
                    [[gt["x"][global_i, 0, t0], gt["y"][global_i, 0, t0],
                      agent_state["length"][global_i], agent_state["width"][global_i],
                      gt["heading"][global_i, 0, t0]]],
                    dtype=torch.float32,
                )
                corners = get_2d_box_corners(box)[0].cpu().numpy()
                poly = MplPolygon(corners, facecolor="green", edgecolor="darkgreen",
                                  linewidth=1, alpha=0.3, zorder=12)
                ax.add_patch(poly)
            except Exception:
                pass

        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_title(f"Scenario {scenario_id} | {n_agents} agents{ade_str}")

        legend_elements = [
            Patch(facecolor="green", alpha=0.5, label="GT"),
            Patch(facecolor="blue", alpha=0.3, label=f"Predictions ({n_show} rollouts)"),
            Patch(facecolor="none", edgecolor="black", label="Road Edges"),
        ]
        ax.legend(handles=legend_elements, loc="upper right")

        fig.tight_layout()
        fig.savefig(os.path.join(viz_dir, f"scenario_{scenario_id}.png"), dpi=150)
        plt.close(fig)

    log.info("Saved %d scenario visualizations to %s", len(unique_scenarios), viz_dir)


def _visualize_scenarios_gif(gt, sim, agent_state, road_edges, results_df,
                              output_dir, num_maps=5, rollout_idx=0, fps=10):
    """Create per-scenario animated GIFs showing agents moving along GT and sim trajectories.

    Each frame shows: road edges, GT positions (green), sim positions (blue),
    GT trajectory history (green trail), sim trajectory history (blue trail),
    and bounding boxes at current positions.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPolygon, Patch
    from PIL import Image
    import tempfile

    gif_dir = os.path.join(output_dir, "gif")
    os.makedirs(gif_dir, exist_ok=True)

    scenario_ids = gt["scenario_id"][:, 0]
    unique_scenarios = np.unique(scenario_ids)
    unique_scenarios = unique_scenarios[unique_scenarios >= 0][:num_maps]

    sim_steps = gt["x"].shape[2] if gt["x"].ndim == 3 else gt["x"].shape[1]
    r = min(rollout_idx, sim["x"].shape[1] - 1)

    for scenario_id in unique_scenarios:
        agent_mask = scenario_ids == scenario_id
        agent_indices = np.where(agent_mask)[0]
        n_agents = len(agent_indices)
        ade_str = f" | ADE={results_df.loc[scenario_id, 'ade']:.1f}" if (results_df is not None and scenario_id in results_df.index) else ""
        re_segments = _extract_scenario_road_segments(road_edges, scenario_id)

        # Compute axis limits from GT + road edges
        all_x, all_y = [], []
        gt_valid = gt["valid"][agent_mask, 0, :].astype(bool)
        for local_i, global_i in enumerate(agent_indices):
            v = gt_valid[local_i]
            if v.any():
                all_x.append(gt["x"][global_i, 0, v])
                all_y.append(gt["y"][global_i, 0, v])
        for rx, ry in re_segments:
            all_x.append(rx)
            all_y.append(ry)
        if not all_x:
            continue
        all_x = np.concatenate(all_x)
        all_y = np.concatenate(all_y)
        margin = 20
        xlim = (all_x.min() - margin, all_x.max() + margin)
        ylim = (all_y.min() - margin, all_y.max() + margin)

        # Render each frame
        frames = []
        with tempfile.TemporaryDirectory() as tmpdir:
            for t in range(sim_steps):
                fig, ax = plt.subplots(figsize=(10, 10))

                # Road edges
                for rx, ry in re_segments:
                    ax.plot(rx, ry, "k-", linewidth=0.8, alpha=0.4)

                for local_i, global_i in enumerate(agent_indices):
                    v = gt_valid[local_i]
                    if not v.any():
                        continue

                    # GT trail (history up to t)
                    t_end = min(t + 1, sim_steps)
                    v_hist = v[:t_end]
                    if v_hist.any():
                        gx = gt["x"][global_i, 0, :t_end][v_hist]
                        gy = gt["y"][global_i, 0, :t_end][v_hist]
                        ax.plot(gx, gy, "-", color="green", linewidth=1.5, alpha=0.5)

                    # Sim trail (history up to t)
                    sx_hist = sim["x"][global_i, r, :t_end]
                    sy_hist = sim["y"][global_i, r, :t_end]
                    valid_sim = sx_hist > -9000
                    if valid_sim.any():
                        ax.plot(sx_hist[valid_sim], sy_hist[valid_sim],
                                "-", color="blue", linewidth=1.5, alpha=0.5)

                    # Current positions with bounding boxes
                    if t < sim_steps and v[t]:
                        gx_t = float(gt["x"][global_i, 0, t])
                        gy_t = float(gt["y"][global_i, 0, t])
                        gh_t = float(gt["heading"][global_i, 0, t])
                        w = float(agent_state["width"][global_i])
                        l = float(agent_state["length"][global_i])

                        # GT bounding box
                        corners_gt = _bbox_corners(gx_t, gy_t, gh_t, l, w)
                        poly_gt = MplPolygon(corners_gt, facecolor="green",
                                             edgecolor="darkgreen", linewidth=1,
                                             alpha=0.4, zorder=12)
                        ax.add_patch(poly_gt)

                        # Sim bounding box
                        sx_t = float(sim["x"][global_i, r, t])
                        sy_t = float(sim["y"][global_i, r, t])
                        sh_t = float(sim["heading"][global_i, r, t])
                        if sx_t > -9000:
                            corners_sim = _bbox_corners(sx_t, sy_t, sh_t, l, w)
                            poly_sim = MplPolygon(corners_sim, facecolor="blue",
                                                  edgecolor="darkblue", linewidth=1,
                                                  alpha=0.4, zorder=11)
                            ax.add_patch(poly_sim)

                ax.set_xlim(xlim)
                ax.set_ylim(ylim)
                ax.set_aspect("equal")
                ax.set_title(f"Scenario {scenario_id} | Step {t}/{sim_steps-1} | "
                             f"{n_agents} agents{ade_str}")

                legend_elements = [
                    Patch(facecolor="green", alpha=0.4, label="GT"),
                    Patch(facecolor="blue", alpha=0.4, label="Sim"),
                    Patch(facecolor="none", edgecolor="black", label="Road Edges"),
                ]
                ax.legend(handles=legend_elements, loc="upper right", fontsize=8)

                frame_path = os.path.join(tmpdir, f"frame_{t:03d}.png")
                fig.savefig(frame_path, dpi=100, bbox_inches="tight")
                plt.close(fig)
                frames.append(Image.open(frame_path).copy())

            # Save GIF
            if frames:
                gif_path = os.path.join(gif_dir, f"scenario_{scenario_id}.gif")
                duration = int(1000 / fps)
                frames[0].save(
                    gif_path, save_all=True, append_images=frames[1:],
                    duration=duration, loop=0,
                )

        log.info("  Saved GIF for scenario %d (%d agents, %d frames)",
                 scenario_id, n_agents, sim_steps)

    log.info("Saved %d scenario GIFs to %s", len(unique_scenarios), gif_dir)


def _bbox_corners(x, y, heading, length, width):
    """Compute 4 corners of a bounding box."""
    cos_h = np.cos(heading)
    sin_h = np.sin(heading)
    hl, hw = length / 2, width / 2
    corners = np.array([
        [x + hl * cos_h - hw * sin_h, y + hl * sin_h + hw * cos_h],
        [x + hl * cos_h + hw * sin_h, y + hl * sin_h - hw * cos_h],
        [x - hl * cos_h + hw * sin_h, y - hl * sin_h - hw * cos_h],
        [x - hl * cos_h - hw * sin_h, y - hl * sin_h + hw * cos_h],
    ])
    return corners


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # Deterministic
    import random
    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    if "DRIVE_BINARIES_DATA_ROOT" not in os.environ:
        print("ERROR: DRIVE_BINARIES_DATA_ROOT not set")
        sys.exit(1)

    config = load_realism_config()
    realism_cfg = config.get("realism", {})
    planner_cfg = config.get("planner", {})
    planner_type = planner_cfg.get("type", "idm")
    type_cfg = planner_cfg.get(planner_type, {})

    split = str(realism_cfg.get("split", "training"))
    num_rollouts = int(realism_cfg.get("num_rollouts", 32))
    init_steps = int(realism_cfg.get("init_steps", 10))
    episode_length = int(realism_cfg.get("episode_length", 91))
    raw_metrics_device = realism_cfg.get("device", "auto")
    raw_num_workers = realism_cfg.get("num_workers", "auto")
    sim_steps = episode_length - init_steps  # 81
    viz = str(realism_cfg.get("viz", "False")).lower() in ("true", "1", "yes")
    viz_maps = int(realism_cfg.get("viz_maps", 5))
    eval_mode = str(realism_cfg.get("eval_mode", "closed_loop"))
    disambiguate_dup_sids = str(
        realism_cfg.get("disambiguate_duplicate_scenario_ids", "True")
    ).lower() in ("true", "1", "yes")

    # For open_loop prediction: use init_steps=0 so GT covers full 91 steps (0-90).
    # The model expects steps 0-10 as history, not steps 10-20.
    if eval_mode == "open_loop":
        init_steps = 0
        sim_steps = episode_length - init_steps  # 91

    map_ids = _parse_map_ids(config.get("map_ids"), split)
    num_target_maps = len(map_ids)

    from pufferlib.hardware import apply_omp_num_threads, recommend_realism_config

    hw_plan = recommend_realism_config(
        planner_type=planner_type,
        metrics_device=raw_metrics_device,
        planner_device=type_cfg.get("device", "auto") if isinstance(type_cfg, dict) else "auto",
        num_workers=raw_num_workers,
        batch_size=type_cfg.get("batch_size", "auto") if isinstance(type_cfg, dict) else "auto",
        num_maps=num_target_maps,
        num_rollouts=num_rollouts,
    )
    apply_omp_num_threads(hw_plan.omp_num_threads)
    device = hw_plan.metrics_device
    resolved_type_cfg = dict(type_cfg) if isinstance(type_cfg, dict) else {}
    resolved_type_cfg["device"] = hw_plan.planner_device
    if hw_plan.batch_size is not None:
        resolved_type_cfg["batch_size"] = hw_plan.batch_size

    # Output directory
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_wosac_{planner_type}"
    output_dir = config.get("output_dir")
    if output_dir is None:
        exp_root = os.environ.get("PUFFER_EXP_ROOT", "experiments")
        output_dir = os.path.join(exp_root, run_id)
    else:
        output_dir = os.path.join(output_dir, run_id)
    os.makedirs(output_dir, exist_ok=True)

    # Logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-5s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(os.path.join(output_dir, "realism.log"), mode="w"),
        ],
    )

    # Save config
    config_path = os.path.join(output_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2, default=str)

    log.info("=" * 60)
    log.info("WOSAC REALISM EVALUATION")
    log.info("=" * 60)
    log.info("Output:      %s", output_dir)
    log.info("Eval mode:   %s", eval_mode)
    log.info("Planner:     %s", planner_type)
    for k, v in type_cfg.items():
        if v != "" and v is not None:
            log.info("  %s: %s", k, v)
    log.info("Split:       %s", split)
    log.info("Maps:        %d  (%s)", num_target_maps, config.get("map_ids", "all"))
    log.info("Rollouts:    %d", num_rollouts)
    log.info("Init steps:  %d  |  Sim steps: %d", init_steps, sim_steps)
    log.info(
        "Hardware:    metrics=%s (workers=%d, omp_threads=%d) | planner=%s%s",
        hw_plan.metrics_device,
        hw_plan.num_workers,
        hw_plan.omp_num_threads,
        hw_plan.planner_device,
        f" (batch_size={hw_plan.batch_size})" if hw_plan.batch_size is not None else "",
    )
    if viz:
        log.info("Viz:         ON  (first %d maps)", viz_maps)
    log.info("=" * 60)

    from pufferlib.ocean.drive.drive import Drive
    from pufferlib.evaluation.config import ActionConfig
    from pufferlib.ocean.benchmark.evaluator import WOSACEvaluator

    action_config = ActionConfig()

    # Build WOSACEvaluator config using the resolved hardware plan consistently
    wosac_config = {
        "eval": {
            "wosac_init_steps": init_steps,
            "wosac_num_rollouts": num_rollouts,
            "num_workers": hw_plan.num_workers,
        },
        "train": {"device": device},
    }
    evaluator = WOSACEvaluator(wosac_config)

    # Pre-load SMART model once if needed
    smart_model = None
    smart_codebooks = None
    if planner_type == "smart":
        from pufferlib.planning.smart import load_smart_model
        smart_model, motion_cb, map_cb = load_smart_model(
            str(resolved_type_cfg.get("weights_path", "")),
            hw_plan.planner_device,
        )
        smart_codebooks = (motion_cb, map_cb)

    total_start = time.perf_counter()

    # --- Load all maps deterministically with use_all_maps=True ---
    # Read env settings from [env] section of realism.ini
    realism_ini = os.path.join(_CONFIG_DIR, "realism.ini")
    env_cfg = config.get("env", {})
    action_type = str(env_cfg.get("action_type", "continuous"))
    control_mode = "control_wosac"
    env_extra_kwargs = {}
    if planner_type in _CONDITIONED_PLANNERS:
        # DriveConditioned needs the 9-float creward block appended to the obs.
        env_extra_kwargs["reward_conditioning"] = True
        # Prefer creward_profiles list (round-robin across agents in C); fall
        # back to the legacy explicit creward.* fields for older [planner.conditioned].
        profiles = type_cfg.get("creward_profiles", None)
        if profiles:
            env_extra_kwargs["creward_deterministic"] = True
            env_extra_kwargs["creward_traffic"] = list(profiles)
            log.info("Loaded %d creward profile(s) for %s", len(profiles), planner_type)
        else:
            creward_ego = {k: float(v) for k, v in (type_cfg.get("creward", {}) or {}).items()
                           if v != "" and v is not None}
            if creward_ego:
                env_extra_kwargs["creward_deterministic"] = True
                env_extra_kwargs["creward_traffic"] = [tuple([
                    creward_ego.get("delta_goal", 0.0),
                    creward_ego.get("alpha_collision", 0.0),
                    creward_ego.get("alpha_boundary", 0.0),
                    creward_ego.get("alpha_comfort", 0.0),
                    creward_ego.get("alpha_l_align", 0.0),
                    creward_ego.get("alpha_vel_align", 0.0),
                    creward_ego.get("alpha_l_center", 0.0),
                    creward_ego.get("alpha_center_bias", 0.0),
                    creward_ego.get("alpha_reverse", 0.0),
                ])]
                log.info("Pinned creward: %s", creward_ego)

    env = Drive(
        num_maps=num_target_maps,
        num_agents=num_target_maps * 50,  # enough to cover all maps
        split=split,
        control_mode=control_mode,
        init_mode="create_all_valid",
        init_steps=init_steps,
        episode_length=episode_length,
        action_type=action_type,
        goal_behavior=int(env_cfg.get("goal_behavior", 3)),
        collision_behavior=int(env_cfg.get("collision_behavior", 0)),
        offroad_behavior=int(env_cfg.get("offroad_behavior", 0)),
        max_controlled_agents=-1,
        use_all_maps=True,
        ini_file=realism_ini,
        num_workers=hw_plan.num_workers,
        **env_extra_kwargs,
    )

    log.info("Loaded %d maps, %d agents (use_all_maps=True)", env.num_envs, env.num_agents)

    # --- Dispatch by eval_mode ---
    if eval_mode == "closed_loop":
        gt, sim, sim_valid, agent_state, road_edges = _evaluate_batch(
            env, planner_type, resolved_type_cfg, action_config,
            num_rollouts, sim_steps, episode_length,
            smart_model=smart_model, smart_codebooks=smart_codebooks,
            viz=viz, viz_maps=viz_maps, output_dir=output_dir,
        )
    elif eval_mode == "open_loop":
        gt, sim, sim_valid, agent_state, road_edges = _evaluate_open_loop(
            env, planner_type, resolved_type_cfg, action_config,
            num_rollouts, sim_steps, episode_length,
            smart_model, smart_codebooks,
        )
    elif eval_mode == "ground_truth":
        gt, sim, sim_valid, agent_state, road_edges = _evaluate_ground_truth(
            env, num_rollouts, sim_steps,
        )
    else:
        log.error("Unknown eval_mode: %s (expected: closed_loop, open_loop, ground_truth)", eval_mode)
        sys.exit(1)

    if disambiguate_dup_sids:
        disambiguate_duplicate_scenario_ids(env, gt, road_edges)
    else:
        _warn_duplicate_scenario_ids(gt, env.num_envs)
    results = _compute_and_collect(
        evaluator, gt, sim, sim_valid, agent_state, road_edges, num_rollouts,
    )

    env.close()
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()
    gc.collect()

    if results is None or len(results) == 0:
        log.error("No maps processed!")
        sys.exit(1)

    log.info("-" * 60)
    log.info("Total scenarios: %d", len(results))

    # Print results
    log.info("=" * 60)
    log.info("WOSAC REALISM RESULTS — %s", planner_type.upper())
    log.info("=" * 60)

    meta_score = results["realism_meta_score"].mean()
    log.info("Realism meta-score:  %.4f", meta_score)
    # Exclude agents with no valid steps (ADE=0 from division-by-zero guard)
    valid_ade = results[results["ade"] > 0]
    log.info("ADE:                 %.4f  (%d/%d agents with valid steps)",
             valid_ade["ade"].mean() if len(valid_ade) > 0 else 0.0,
             len(valid_ade), len(results))
    log.info("minADE:              %.4f", valid_ade["min_ade"].mean() if len(valid_ade) > 0 else 0.0)
    log.info("-" * 60)

    # Per-metric breakdown
    metric_names = [
        "linear_speed", "linear_acceleration", "angular_speed", "angular_acceleration",
        "distance_to_nearest_object", "time_to_collision", "collision_indication",
        "distance_to_road_edge", "offroad_indication",
    ]
    for name in metric_names:
        col = f"likelihood_{name}"
        if col in results.columns:
            log.info("  %-35s %.4f", name, results[col].mean())

    # WOSAC bucketed metrics (from Waymo aggregate_metrics_to_buckets)
    _BUCKETS = {
        "Kinematic": ["linear_speed", "linear_acceleration", "angular_speed", "angular_acceleration"],
        "Interactive": ["distance_to_nearest_object", "collision_indication", "time_to_collision"],
        "Map-based": ["distance_to_road_edge", "offroad_indication"],
    }
    _WEIGHTS = {
        "linear_speed": 0.05, "linear_acceleration": 0.05,
        "angular_speed": 0.05, "angular_acceleration": 0.05,
        "distance_to_nearest_object": 0.10, "collision_indication": 0.25, "time_to_collision": 0.10,
        "distance_to_road_edge": 0.10, "offroad_indication": 0.25,
    }
    log.info("-" * 60)
    bucket_scores = {}
    for bucket_name, bucket_metrics in _BUCKETS.items():
        w_sum = sum(_WEIGHTS[m] for m in bucket_metrics)
        score_waymo = float(sum(_WEIGHTS[m] * results[f"likelihood_{m}"].mean() for m in bucket_metrics) / w_sum)
        score_puffer = float(np.mean([results[f"likelihood_{m}"].mean() for m in bucket_metrics]))
        bucket_scores[bucket_name] = (score_waymo, score_puffer)
        log.info("  %-25s waymo=%.4f  puffer=%.4f", bucket_name, score_waymo, score_puffer)

    log.info("=" * 60)
    total_time = time.perf_counter() - total_start
    log.info("Total time: %.1fs", total_time)

    results_path = os.path.join(output_dir, "wosac_results.csv")
    results.to_csv(results_path)
    log.info("Per-scenario results: %s", results_path)

    agg = {
        "planner_type": planner_type,
        "realism_meta_score": float(meta_score),
        "ade": float(valid_ade["ade"].mean()) if len(valid_ade) > 0 else 0.0,
        "min_ade": float(valid_ade["min_ade"].mean()) if len(valid_ade) > 0 else 0.0,
        "num_maps": len(results),
        "total_agents": int(results["num_agents"].sum()) if "num_agents" in results.columns else len(results),
        "num_rollouts": num_rollouts,
    }
    for name in metric_names:
        col = f"likelihood_{name}"
        if col in results.columns:
            agg[col] = float(results[col].mean())
    for bucket_name, (score_waymo, score_puffer) in bucket_scores.items():
        key = bucket_name.lower().replace('-', '_')
        agg[f"bucket_{key}_waymo"] = score_waymo
        agg[f"bucket_{key}_puffer"] = score_puffer

    agg_path = os.path.join(output_dir, "wosac_summary.json")
    with open(agg_path, "w") as f:
        json.dump(agg, f, indent=2)
    log.info("Summary: %s", agg_path)

    # Visualize scenarios
    if viz:
        _visualize_scenarios(gt, sim, agent_state, road_edges, results,
                             output_dir, num_maps=viz_maps)
        _visualize_scenarios_gif(gt, sim, agent_state, road_edges, results,
                                  output_dir, num_maps=viz_maps)

    return agg


if __name__ == "__main__":
    main()
