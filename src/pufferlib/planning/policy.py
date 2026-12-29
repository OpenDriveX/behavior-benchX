# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Policy-based planner using trained neural network."""

import logging
from dataclasses import dataclass
import numpy as np

import torch

from .base import BasePlanner

log = logging.getLogger("planning")


@dataclass
class PPOConfig:
    """Configuration for policy planner."""

    weights_path: str = ""
    device: str = "auto"
    # Network architecture (must match checkpoint)
    input_size: int = 64
    hidden_size: int = 256
    # Action type the policy was trained with
    policy_action_type: str = "discrete"
    # Stochastic sampling (for diverse rollouts)
    stochastic: bool = False
    temperature: float = 1.0
    # Discrete action space (7 accel × 13 steer)
    accel_values: np.ndarray = None
    steer_values: np.ndarray = None
    # Policy class in pufferlib.ocean.torch (e.g. "Drive" or "DriveConditioned").
    policy_class_name: str = "Drive"
    # Whether the policy was trained with reward_conditioning (appends 9-dim
    # creward block to obs). Must match the training config of the checkpoint.
    reward_conditioning: bool = False

    def __post_init__(self):
        self._accel_is_default = self.accel_values is None
        self._steer_is_default = self.steer_values is None
        if self.accel_values is None:
            self.accel_values = np.array(
                [-4.0, -2.67, -1.33, 0.0, 1.33, 2.67, 4.0], dtype=np.float32
            )
        if self.steer_values is None:
            self.steer_values = np.linspace(-1.0, 1.0, 13, dtype=np.float32)


def _make_drive_space_proxy(env, action_type: str, reward_conditioning: bool = False):
    """Lightweight space-metadata proxy avoiding 100-map C Drive() instantiation."""
    import gymnasium

    from pufferlib.ocean.drive import binding

    dynamics_model = getattr(env, "dynamics_model", "classic")
    emit_jerk_ego_obs = bool(getattr(env, "emit_jerk_ego_obs", False))
    include_global_state = bool(getattr(env, "include_global_state", False))
    ego_features = (
        binding.EGO_FEATURES_JERK
        if (dynamics_model == "jerk" or emit_jerk_ego_obs)
        else binding.EGO_FEATURES_CLASSIC
    )
    max_partner_objects = int(getattr(env, "max_partner_objects", binding.MAX_OBS_PARTNERS))
    partner_features = int(getattr(env, "partner_features", binding.PARTNER_FEATURES))
    max_road_objects = int(getattr(env, "max_road_objects", binding.MAX_ROAD_SEGMENT_OBSERVATIONS))
    road_features = int(getattr(env, "road_features", binding.ROAD_FEATURES))
    creward_features = binding.CREWARD_FEATURES if reward_conditioning else 0
    global_state_features = 7 if include_global_state else 0
    num_obs = (
        ego_features
        + max_partner_objects * partner_features
        + max_road_objects * road_features
        + creward_features
        + global_state_features
    )
    obs_space = gymnasium.spaces.Box(low=-np.inf, high=np.inf, shape=(num_obs,), dtype=np.float32)
    if action_type == "discrete":
        act_space = gymnasium.spaces.MultiDiscrete([4 * 3] if dynamics_model == "jerk" else [7 * 13])
    elif action_type == "continuous":
        act_space = gymnasium.spaces.Box(low=-1, high=1, shape=(2,), dtype=np.float32)
    else:
        raise ValueError(f"action_type must be 'discrete' or 'continuous', got {action_type!r}")

    class _DriveSpaceProxy:
        pass

    proxy = _DriveSpaceProxy()
    proxy.dynamics_model = dynamics_model
    proxy.emit_jerk_ego_obs = emit_jerk_ego_obs
    proxy.include_global_state = include_global_state
    proxy.reward_conditioning = int(bool(reward_conditioning))
    proxy.ego_features = ego_features
    proxy.max_partner_objects = max_partner_objects
    proxy.partner_features = partner_features
    proxy.max_road_objects = max_road_objects
    proxy.road_features = road_features
    proxy.creward_features = creward_features
    proxy.global_state_features = global_state_features
    proxy.num_obs = num_obs
    proxy.single_observation_space = obs_space
    proxy.single_action_space = act_space
    proxy.observation_space = obs_space
    proxy.action_space = act_space
    return proxy


def _build_action_luts(env, config, device):
    """Build normalized GPU lookup tables matching drive.h action decoding."""
    accel_vals = np.asarray(config.accel_values, dtype=np.float32)
    steer_vals = np.asarray(config.steer_values, dtype=np.float32)
    if getattr(env, "dynamics_model", "classic") == "jerk":
        if getattr(config, "_accel_is_default", False):
            accel_vals = np.array([-15.0, -4.0, 0.0, 4.0], dtype=np.float32)
        if getattr(config, "_steer_is_default", False):
            steer_vals = np.array([-4.0, 0.0, 4.0], dtype=np.float32)
        # Match drive.h asymmetric continuous JERK decoding:
        # a_long_action < 0 -> * (-JERK_LONG[0] = 15.0), >= 0 -> * (JERK_LONG[3] = 4.0)
        neg_scale = float(max(-np.min(accel_vals), 15.0)) if accel_vals.size > 0 else 15.0
        pos_scale = float(max(np.max(accel_vals), 4.0)) if accel_vals.size > 0 else 4.0
        accel_norm = np.where(
            accel_vals < 0.0, accel_vals / neg_scale, accel_vals / pos_scale
        ).astype(np.float32)
        steer_scale = float(max(np.max(np.abs(steer_vals)), 4.0)) if steer_vals.size > 0 else 4.0
        steer_norm = (steer_vals / steer_scale).astype(np.float32)
    else:
        accel_scale = float(np.max(np.abs(accel_vals))) if accel_vals.size > 0 else 0.0
        steer_scale = float(np.max(np.abs(steer_vals))) if steer_vals.size > 0 else 0.0
        accel_norm = (
            accel_vals / accel_scale if accel_scale > 0.0 else np.zeros_like(accel_vals)
        ).astype(np.float32)
        steer_norm = (
            steer_vals / steer_scale if steer_scale > 0.0 else np.zeros_like(steer_vals)
        ).astype(np.float32)
    return (
        torch.from_numpy(accel_norm).float().to(device),
        torch.from_numpy(steer_norm).float().to(device),
        len(steer_vals),
    )


class PPOPlanner(BasePlanner):
    """
    Planner that uses a trained neural network policy with LSTM.

    The policy outputs discrete actions which are converted to continuous.
    Uses LSTMWrapper to maintain temporal state across steps.
    """

    def __init__(
        self,
        env,
        agent_idx: int,
        action_lb: np.ndarray,
        action_ub: np.ndarray,
        config: PPOConfig,
        policy=None,
    ):
        super().__init__(
            horizon=1,  # Policy is reactive, no horizon
            action_dim=len(action_lb),
            action_lb=action_lb,
            action_ub=action_ub,
        )
        self.env = env
        self.agent_idx = agent_idx
        self.config = config
        from pufferlib.hardware import resolve_device

        self.device = torch.device(resolve_device(config.device, workload="ppo_inference"))

        if policy is not None:
            self.policy = policy
        else:
            # Import and create policy with matching architecture
            from pufferlib.ocean import torch as pt
            from pufferlib.models import LSTMWrapper

            policy_cls = getattr(pt, config.policy_class_name)

            # Lightweight space proxy avoids spinning up a full 100-map C Drive env just for metadata
            policy_env = _make_drive_space_proxy(
                env,
                action_type=config.policy_action_type,
                reward_conditioning=bool(config.reward_conditioning),
            )

            base_policy = policy_cls(
                policy_env,
                input_size=config.input_size,
                hidden_size=config.hidden_size,
            )

            # Wrap with LSTM (matching training architecture)
            self.policy = LSTMWrapper(
                policy_env, base_policy,
                input_size=config.hidden_size,
                hidden_size=config.hidden_size,
            ).to(self.device)
            self.policy.eval()

        # LSTM hidden state (initialized on first plan() call)
        self.lstm_h = None
        self.lstm_c = None

        # Pre-allocated observation buffer (avoids repeated CPU→GPU alloc+transfer)
        self._obs_buffer = None

        # Pre-computed GPU lookup tables for action decoding (avoids GPU→CPU sync per call)
        self._accel_lut, self._steer_lut, self._num_steer = _build_action_luts(
            env, config, self.device
        )

        # Load weights
        if policy is None and config.weights_path:
            self._load_weights(config.weights_path)

    def _load_weights(self, weights_path: str):
        """Load policy weights from ``.safetensors`` or legacy ``.pt`` checkpoint."""
        from pufferlib.checkpoints import load_weights_state_dict

        new_state_dict = load_weights_state_dict(weights_path, device=self.device)
        result = self.policy.load_state_dict(new_state_dict, strict=False)
        if result.missing_keys:
            log.warning("Missing keys when loading weights: %s", result.missing_keys)
        if result.unexpected_keys:
            log.warning("Unexpected keys when loading weights: %s", result.unexpected_keys)
        log.info("Loaded policy weights from %s", weights_path)

    @property
    def last_value(self) -> float:
        """Lazy GPU sync — only triggers when uncertainty analysis actually reads it."""
        if hasattr(self, '_last_value_tensor') and self._last_value_tensor is not None:
            return self._last_value_tensor.mean().item()
        return 0.0

    @last_value.setter
    def last_value(self, val):
        pass  # ignored — use _last_value_tensor instead

    @property
    def population_size(self) -> int:
        """Number of candidates (always 1 for policy planner)."""
        return 1

    @property
    def supports_trajectory_proposals(self) -> bool:
        """No trajectory proposals for policy planner."""
        return False

    def plan(
        self, current_step: int = 0, obs: np.ndarray = None, extract_trajectories: bool = False
    ) -> np.ndarray:
        """
        Plan next action using the policy network.

        Supports both single obs (obs_dim,) and batch obs (N, obs_dim).
        - Single: uses persistent LSTM state across steps, returns (2,)
        - Batch: uses zero LSTM state (no cross-call persistence), returns (N, 2)

        Args:
            current_step: Current episode step (ignored)
            obs: Observation array, shape (obs_dim,) or (N, obs_dim)
            extract_trajectories: Ignored for this planner

        Returns:
            Continuous action (2,) or (N, 2) matching input batch dimension
        """
        if obs is None:
            raise ValueError("PPOPlanner requires observation input")

        single = obs.ndim == 1
        obs = np.atleast_2d(obs)
        batch_size = obs.shape[0]

        if self.device.type == "cpu":
            obs_t = torch.from_numpy(np.ascontiguousarray(obs, dtype=np.float32))
        else:
            # Reuse pre-allocated GPU buffer (avoids alloc + .float() + .to() per call)
            if (
                self._obs_buffer is None
                or self._obs_buffer.shape[0] != batch_size
                or self._obs_buffer.shape[1] != obs.shape[1]
            ):
                self._obs_buffer = torch.empty(
                    batch_size, obs.shape[1], dtype=torch.float32, device=self.device)
            self._obs_buffer.copy_(torch.as_tensor(obs, dtype=torch.float32))
            obs_t = self._obs_buffer

        # LSTM state: persistent for both single and batch modes
        if self.lstm_h is None or self.lstm_h.shape[0] != batch_size:
            self.lstm_h = torch.zeros(batch_size, self.config.hidden_size, device=self.device)
            self.lstm_c = torch.zeros(batch_size, self.config.hidden_size, device=self.device)
        state = {"lstm_h": self.lstm_h, "lstm_c": self.lstm_c}

        with torch.inference_mode():
            action_logits, value = self.policy.forward_eval(obs_t, state)

        # Store logits/value lazily (no GPU sync — only materialized when accessed)
        self.last_logits = action_logits
        self._last_value_tensor = value

        # Persist LSTM state
        self.lstm_h = state["lstm_h"]
        self.lstm_c = state["lstm_c"]

        # Decode actions entirely on GPU — single CPU transfer at the end
        if isinstance(action_logits, (list, tuple)):
            if len(action_logits) == 1:
                flat_idx = self._sample_action_gpu(action_logits[0])
                accel_idx = flat_idx // self._num_steer
                steer_idx = flat_idx % self._num_steer
            else:
                accel_idx = self._sample_action_gpu(action_logits[0])
                steer_idx = self._sample_action_gpu(action_logits[1])
        elif hasattr(action_logits, 'mean'):
            if self.config.stochastic and hasattr(action_logits, 'sample'):
                temp = float(self.config.temperature)
                if temp <= 0.0:
                    raise ValueError(f"temperature must be > 0 for stochastic sampling, got {temp}")
                if temp != 1.0 and hasattr(action_logits, 'stddev'):
                    act_cont = action_logits.mean + torch.randn_like(action_logits.mean) * (action_logits.stddev * temp)
                else:
                    act_cont = action_logits.sample()
            else:
                act_cont = action_logits.mean
            result = torch.stack([
                act_cont[:, 0].clamp(self.action_lb[0], self.action_ub[0]),
                act_cont[:, 1].clamp(self.action_lb[1], self.action_ub[1]),
            ], dim=-1).cpu().numpy().astype(np.float32)
            return result[0] if single else result
        else:
            flat_idx = self._sample_action_gpu(action_logits)
            accel_idx = flat_idx // self._num_steer
            steer_idx = flat_idx % self._num_steer

        # GPU LUT lookup + single CPU transfer
        result = torch.stack(
            [self._accel_lut[accel_idx], self._steer_lut[steer_idx]], dim=-1
        ).cpu().numpy()
        return result[0] if single else result

    def _sample_action_gpu(self, logits: torch.Tensor) -> torch.Tensor:
        """Sample action index on GPU (no CPU transfer)."""
        if self.config.stochastic:
            temp = float(self.config.temperature)
            if temp <= 0.0:
                raise ValueError(f"temperature must be > 0 for stochastic sampling, got {temp}")
            probs = torch.softmax(logits / temp, dim=-1)
            probs = torch.nan_to_num(probs, 1e-8, 1e-8, 1e-8)
            return torch.multinomial(probs, num_samples=1, replacement=True).squeeze(-1)
        return torch.argmax(logits, dim=-1)

    def _sample_action(self, logits: torch.Tensor) -> np.ndarray:
        """Sample action index from logits (stochastic) or take argmax (deterministic)."""
        if self.config.stochastic:
            temp = float(self.config.temperature)
            if temp <= 0.0:
                raise ValueError(f"temperature must be > 0 for stochastic sampling, got {temp}")
            probs = torch.softmax(logits / temp, dim=-1)
            probs = torch.nan_to_num(probs, 1e-8, 1e-8, 1e-8)
            idx = torch.multinomial(probs, num_samples=1, replacement=True).squeeze(-1)
            return idx.cpu().numpy()
        else:
            return torch.argmax(logits, dim=-1).cpu().numpy()

    def plot(self, ax, state, axis_limits=None):
        """No visualization for policy planner."""
        pass

    def save_lstm_state(self):
        """Save current LSTM state for later restoration."""
        if self.lstm_h is not None:
            self._saved_lstm_h = self.lstm_h.clone()
            self._saved_lstm_c = self.lstm_c.clone()
        else:
            self._saved_lstm_h = None
            self._saved_lstm_c = None

    def restore_lstm_state(self):
        """Restore previously saved LSTM state."""
        self.lstm_h = self._saved_lstm_h
        self.lstm_c = self._saved_lstm_c

    def restore_lstm_state_broadcast(self, batch_size: int):
        """Restore saved LSTM state, broadcast to given batch size.

        Saved state shape: (M, hidden_size) where M = num_other_agents.
        Repeats the full agent pattern N = batch_size // M times:
        [agent1, agent2, ..., agentM, agent1, agent2, ..., agentM, ...]

        This matches the interleaved obs layout from batch_env.
        """
        if self._saved_lstm_h is None:
            self.lstm_h = None
            self.lstm_c = None
            return
        M = self._saved_lstm_h.shape[0]
        N = batch_size // M
        self.lstm_h = self._saved_lstm_h.repeat(N, 1)
        self.lstm_c = self._saved_lstm_c.repeat(N, 1)

    def reset(self):
        """Reset LSTM state for new episode."""
        self.lstm_h = None
        self.lstm_c = None


@dataclass
class WorldModelConfig:
    """Configuration for world model planner."""

    weights_path: str = ""
    device: str = "auto"
    input_size: int = 64
    hidden_size: int = 256
    transition_loss_coef: float = 1.0
    policy_action_type: str = "discrete"
    stochastic: bool = False
    temperature: float = 1.0
    accel_values: np.ndarray = None
    steer_values: np.ndarray = None

    def __post_init__(self):
        self._accel_is_default = self.accel_values is None
        self._steer_is_default = self.steer_values is None
        if self.accel_values is None:
            self.accel_values = np.array(
                [-4.0, -2.67, -1.33, 0.0, 1.33, 2.67, 4.0], dtype=np.float32
            )
        if self.steer_values is None:
            self.steer_values = np.linspace(-1.0, 1.0, 13, dtype=np.float32)


class WorldModelPlanner(BasePlanner):
    """
    Planner using a trained DriveLatentWorldModel with LatentWorldModelWrapper.

    Like PPOPlanner but uses the latent world model architecture.
    Reactive (horizon=1): encodes observation, decodes action at each step.
    """

    def __init__(
        self,
        env,
        agent_idx: int,
        action_lb: np.ndarray,
        action_ub: np.ndarray,
        config: WorldModelConfig,
        policy=None,
    ):
        super().__init__(
            horizon=1,
            action_dim=len(action_lb),
            action_lb=action_lb,
            action_ub=action_ub,
        )
        self.env = env
        self.agent_idx = agent_idx
        self.config = config
        from pufferlib.hardware import resolve_device

        self.device = torch.device(resolve_device(config.device, workload="neural_inference"))

        if policy is not None:
            self.policy = policy
        else:
            from pufferlib.ocean.torch import DriveLatentWorldModel, LatentWorldModelWrapper

            # Lightweight space proxy avoids spinning up a full 100-map C Drive env just for metadata
            policy_env = _make_drive_space_proxy(
                env,
                action_type=config.policy_action_type,
                reward_conditioning=False,
            )

            base_policy = DriveLatentWorldModel(
                policy_env,
                input_size=config.input_size,
                hidden_size=config.hidden_size,
                transition_loss_coef=config.transition_loss_coef,
            )

            self.policy = LatentWorldModelWrapper(
                policy_env, base_policy,
                input_size=config.hidden_size,
                hidden_size=config.hidden_size,
            ).to(self.device)
            self.policy.eval()

        # Latent state (stored in lstm_h slot)
        self.lstm_h = None
        self.lstm_c = None

        self._obs_buffer = None

        self._accel_lut, self._steer_lut, self._num_steer = _build_action_luts(
            env, config, self.device
        )

        if policy is None and config.weights_path:
            self._load_weights(config.weights_path)

    def _load_weights(self, weights_path: str):
        """Load policy weights from ``.safetensors`` or legacy ``.pt`` checkpoint."""
        from pufferlib.checkpoints import load_weights_state_dict

        new_state_dict = load_weights_state_dict(weights_path, device=self.device)
        result = self.policy.load_state_dict(new_state_dict, strict=False)
        if result.missing_keys:
            log.warning("Missing keys when loading weights: %s", result.missing_keys)
        if result.unexpected_keys:
            log.warning("Unexpected keys when loading weights: %s", result.unexpected_keys)
        log.info("Loaded world model weights from %s", weights_path)

    @property
    def last_value(self) -> float:
        if hasattr(self, '_last_value_tensor') and self._last_value_tensor is not None:
            return self._last_value_tensor.mean().item()
        return 0.0

    @last_value.setter
    def last_value(self, val):
        pass

    @property
    def population_size(self) -> int:
        return 1

    @property
    def supports_trajectory_proposals(self) -> bool:
        return False

    def plan(
        self, current_step: int = 0, obs: np.ndarray = None, extract_trajectories: bool = False
    ) -> np.ndarray:
        if obs is None:
            raise ValueError("WorldModelPlanner requires observation input")

        single = obs.ndim == 1
        obs = np.atleast_2d(obs)
        batch_size = obs.shape[0]

        if self.device.type == "cpu":
            obs_t = torch.from_numpy(np.ascontiguousarray(obs, dtype=np.float32))
        else:
            if (
                self._obs_buffer is None
                or self._obs_buffer.shape[0] != batch_size
                or self._obs_buffer.shape[1] != obs.shape[1]
            ):
                self._obs_buffer = torch.empty(
                    batch_size, obs.shape[1], dtype=torch.float32, device=self.device)
            self._obs_buffer.copy_(torch.as_tensor(obs, dtype=torch.float32))
            obs_t = self._obs_buffer

        if self.lstm_h is None or self.lstm_h.shape[0] != batch_size:
            self.lstm_h = torch.zeros(batch_size, self.config.hidden_size, device=self.device)
            self.lstm_c = torch.zeros(batch_size, self.config.hidden_size, device=self.device)
        state = {"lstm_h": self.lstm_h, "lstm_c": self.lstm_c}

        with torch.inference_mode():
            action_logits, value = self.policy.forward_eval(obs_t, state)

        self.last_logits = action_logits
        self._last_value_tensor = value

        self.lstm_h = state["lstm_h"]
        self.lstm_c = state["lstm_c"]

        if isinstance(action_logits, (list, tuple)):
            if len(action_logits) == 1:
                flat_idx = self._sample_action_gpu(action_logits[0])
                accel_idx = flat_idx // self._num_steer
                steer_idx = flat_idx % self._num_steer
            else:
                accel_idx = self._sample_action_gpu(action_logits[0])
                steer_idx = self._sample_action_gpu(action_logits[1])
        elif hasattr(action_logits, 'mean'):
            if self.config.stochastic and hasattr(action_logits, 'sample'):
                temp = float(self.config.temperature)
                if temp <= 0.0:
                    raise ValueError(f"temperature must be > 0 for stochastic sampling, got {temp}")
                if temp != 1.0 and hasattr(action_logits, 'stddev'):
                    act_cont = action_logits.mean + torch.randn_like(action_logits.mean) * (action_logits.stddev * temp)
                else:
                    act_cont = action_logits.sample()
            else:
                act_cont = action_logits.mean
            result = torch.stack([
                act_cont[:, 0].clamp(self.action_lb[0], self.action_ub[0]),
                act_cont[:, 1].clamp(self.action_lb[1], self.action_ub[1]),
            ], dim=-1).cpu().numpy().astype(np.float32)
            return result[0] if single else result
        else:
            flat_idx = self._sample_action_gpu(action_logits)
            accel_idx = flat_idx // self._num_steer
            steer_idx = flat_idx % self._num_steer

        result = torch.stack(
            [self._accel_lut[accel_idx], self._steer_lut[steer_idx]], dim=-1
        ).cpu().numpy()
        return result[0] if single else result

    def _sample_action_gpu(self, logits: torch.Tensor) -> torch.Tensor:
        if self.config.stochastic:
            temp = float(self.config.temperature)
            if temp <= 0.0:
                raise ValueError(f"temperature must be > 0 for stochastic sampling, got {temp}")
            probs = torch.softmax(logits / temp, dim=-1)
            probs = torch.nan_to_num(probs, 1e-8, 1e-8, 1e-8)
            return torch.multinomial(probs, num_samples=1, replacement=True).squeeze(-1)
        return torch.argmax(logits, dim=-1)

    def plot(self, ax, state, axis_limits=None):
        pass

    def save_lstm_state(self):
        if self.lstm_h is not None:
            self._saved_lstm_h = self.lstm_h.clone()
            self._saved_lstm_c = self.lstm_c.clone()
        else:
            self._saved_lstm_h = None
            self._saved_lstm_c = None

    def restore_lstm_state(self):
        self.lstm_h = self._saved_lstm_h
        self.lstm_c = self._saved_lstm_c

    def restore_lstm_state_broadcast(self, batch_size: int):
        if self._saved_lstm_h is None:
            self.lstm_h = None
            self.lstm_c = None
            return
        M = self._saved_lstm_h.shape[0]
        N = batch_size // M
        self.lstm_h = self._saved_lstm_h.repeat(N, 1)
        self.lstm_c = self._saved_lstm_c.repeat(N, 1)

    def reset(self):
        self.lstm_h = None
        self.lstm_c = None


