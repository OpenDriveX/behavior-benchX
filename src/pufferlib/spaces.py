import gymnasium
import numpy as np


try:
    import gym as _gym
    Box = (_gym.spaces.Box, gymnasium.spaces.Box)
    Dict = (_gym.spaces.Dict, gymnasium.spaces.Dict)
    Discrete = (_gym.spaces.Discrete, gymnasium.spaces.Discrete)
    MultiBinary = (_gym.spaces.MultiBinary, gymnasium.spaces.MultiBinary)
    MultiDiscrete = (_gym.spaces.MultiDiscrete, gymnasium.spaces.MultiDiscrete)
    Tuple = (_gym.spaces.Tuple, gymnasium.spaces.Tuple)
except ImportError:
    Box = (gymnasium.spaces.Box,)
    Dict = (gymnasium.spaces.Dict,)
    Discrete = (gymnasium.spaces.Discrete,)
    MultiBinary = (gymnasium.spaces.MultiBinary,)
    MultiDiscrete = (gymnasium.spaces.MultiDiscrete,)
    Tuple = (gymnasium.spaces.Tuple,)


def joint_space(space, n):
    if isinstance(space, Discrete):
        return gymnasium.spaces.MultiDiscrete([space.n] * n)
    elif isinstance(space, MultiDiscrete):
        if len(space.nvec) == 1:
            return gymnasium.spaces.Box(
                low=0, high=int(space.nvec[0] - 1), shape=(n, 1), dtype=space.dtype
            )
        return gymnasium.spaces.Box(
            low=0, high=np.repeat(space.nvec[None] - 1, n, axis=0), shape=(n, len(space)), dtype=space.dtype
        )
    elif isinstance(space, Box):
        if space.low.size > 0 and space.high.size > 0:
            low0 = space.low.flat[0]
            high0 = space.high.flat[0]
            if np.all(space.low == low0) and np.all(space.high == high0):
                return gymnasium.spaces.Box(
                    low=low0.item(), high=high0.item(), shape=(n, *space.shape), dtype=space.dtype
                )
        low = np.repeat(space.low[None], n, axis=0)
        high = np.repeat(space.high[None], n, axis=0)
        return gymnasium.spaces.Box(low=low, high=high, shape=(n, *space.shape), dtype=space.dtype)
    else:
        raise ValueError(f"Unsupported space: {space}")  # noqa: TRY004
