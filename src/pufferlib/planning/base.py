# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Abstract base class for trajectory planners."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class PlanResult:
    """Internal result from planning (for use within planner implementations)."""

    best_action_sequence: np.ndarray  # Shape: (H, action_dim)
    first_action: np.ndarray  # Shape: (action_dim,)
    warm_start: Optional[np.ndarray]  # For MPC-style planners

    # Optional trajectory proposals (for visualization)
    trajectory_proposals: Optional[np.ndarray] = None  # Shape: (N, H+1, 2) or None
    trajectory_costs: Optional[np.ndarray] = None  # Shape: (N,) or None
    elite_indices: Optional[np.ndarray] = None  # Shape: (K,) or None


class BasePlanner(ABC):
    """
    Abstract base class for trajectory planners.

    Planners are self-contained and manage their own environment interactions.
    Each planner plans for a single agent.

    Subclasses that do not read Drive's RL observation vector (e.g., scene-state /
    roadgraph models using ``env.get_state()`` or C snapshots) may set class or
    instance attribute ``requires_observations = False`` so the evaluator can skip
    allocating and computing RL observation buffers.

    Stateless or batch-capable custom subclasses whose ``plan(current_step, obs)``
    accepts a 2D observation array of shape ``(K, obs_dim)`` and returns
    ``(K, action_dim)`` (or ``(K,)`` for discrete actions) may set
    ``supports_batch_obs = True`` so multi-map ``Evaluator`` wavefronts automatically
    batch all active maps into a single forward pass per timestep.
    """

    requires_observations: bool = True
    supports_batch_obs: bool = False

    def __init__(
        self,
        horizon: int,
        action_dim: int,
        action_lb: np.ndarray,
        action_ub: np.ndarray,
    ):
        """
        Initialize the planner.

        Args:
            horizon: Planning horizon (number of timesteps)
            action_dim: Dimension of action space
            action_lb: Lower bounds for actions, shape (action_dim,)
            action_ub: Upper bounds for actions, shape (action_dim,)
        """
        self.horizon = horizon
        self.action_dim = action_dim
        self.action_lb = np.asarray(action_lb, dtype=np.float32)
        self.action_ub = np.asarray(action_ub, dtype=np.float32)

    @abstractmethod
    def plan(self, current_step: int = 0, obs: Optional[np.ndarray] = None, extract_trajectories: bool = False) -> np.ndarray:
        """
        Plan next action for the agent.

        Args:
            current_step: Current episode step (for episode boundary handling)
            obs: Current observation from environment (optional, used by learned planners)
            extract_trajectories: If True, extract trajectory positions for visualization.

        Returns:
            first_action: Action to execute now, shape (action_dim,)
        """
        pass

    @abstractmethod
    def plot(self, ax, state, axis_limits=None):
        """
        Plot trajectory proposals on given matplotlib axes.

        Args:
            ax: Matplotlib axes object
            state: Environment state dict (from env.get_state())
            axis_limits: Optional tuple (xmin, xmax, ymin, ymax)
        """
        pass

    @property
    @abstractmethod
    def population_size(self) -> int:
        """Number of candidate sequences evaluated per iteration."""
        pass

    @property
    def supports_trajectory_proposals(self) -> bool:
        """Whether this planner generates trajectory proposals for visualization."""
        return False

    def reset(self):
        """Reset planner state (e.g., clear warm start history)."""
        pass


class BatchPlanner(ABC):
    """Optional batched planner interface for high-throughput custom model evaluation.

    Custom GPU/CPU models (e.g., transformer/diffusion/flow planners) can implement
    this interface and pass an instance to ``Evaluator.run_batched(...)`` to receive
    synchronized multi-map batches from parallel C simulation threads with zero
    per-map Python overhead.

    Set ``requires_observations = False`` when the model consumes scene snapshots
    (``snapshots`` dict with ``agents``, ``counts``, ``ego_goals``) and/or roadgraphs
    (``env.get_batch_roadgraphs()``) instead of Drive's RL observation vectors.
    Set ``requires_snapshots = True`` (default ``not requires_observations``) to have
    the evaluator populate C-parallel active-agent snapshots on every step.
    """

    requires_observations: bool = True
    requires_snapshots: bool = False

    def reset_batch(
        self,
        env,
        map_ids: list[int],
        ego_action_indices: np.ndarray,
    ) -> None:
        """Called once per wavefront chunk after all sub-envs in ``env`` are reset."""
        pass

    @abstractmethod
    def plan_batch(
        self,
        current_step: int,
        active_mask: np.ndarray,
        obs: Optional[np.ndarray] = None,
        snapshots: Optional[dict] = None,
    ) -> np.ndarray:
        """Compute ego actions for all currently active sub-envs in the chunk.

        Args:
            current_step: Current episode timestep (0-indexed).
            active_mask: ``bool``/``uint8`` array of shape ``(B,)`` marking active sub-envs.
            obs: ``float32`` array of shape ``(B, obs_dim)`` for ego agents when
                ``requires_observations=True``, else ``None``.
            snapshots: Dict ``{"agents": float32[B, max_agents, 8], "counts": int32[B],
                "ego_goals": float64[B, 2]}`` when ``requires_snapshots=True`` or
                ``requires_observations=False``, else ``None``.

        Returns:
            Actions array of shape ``(B, 2)`` float32 (continuous) or ``(B,)`` int32 (discrete).
            Slots where ``active_mask[i] == 0`` are ignored.
        """
        pass

    def close_batch(self) -> None:
        """Called once per wavefront chunk after all sub-envs finish (before env.close())."""
        pass
