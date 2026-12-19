# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Evaluation module for map evaluation."""

from .config import ActionConfig, EvaluatorConfig
from .evaluator import Evaluator, can_use_c_thread_pool
from .metrics import MapMetrics, MetricsWriter


__all__ = [
    "EvaluatorConfig",
    "ActionConfig",
    "MapMetrics",
    "MetricsWriter",
    "Evaluator",
    "can_use_c_thread_pool",
]
