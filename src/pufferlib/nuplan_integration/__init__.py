# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""PufferDrive PPO policy integration for nuPlan evaluation."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .planner import PufferDrivePlanner

__all__ = ["PufferDrivePlanner"]


def __getattr__(name: str):
    if name == "PufferDrivePlanner":
        from .planner import PufferDrivePlanner

        return PufferDrivePlanner
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
