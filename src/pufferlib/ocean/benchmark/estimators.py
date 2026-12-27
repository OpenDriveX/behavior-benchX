"""Simplified estimators to compute log-likelihood of simulated trajs based on https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/wdl_limited/sim_agents_metrics/estimators.py"""


import matplotlib.pyplot as plt
import numpy as np


np.set_printoptions(suppress=True)

_HIST_CPU_LOADED = False
_HIST_CPU_OP = None


def _get_hist_cpu_op():
    global _HIST_CPU_LOADED, _HIST_CPU_OP
    if not _HIST_CPU_LOADED:
        _HIST_CPU_LOADED = True
        try:
            import torch
            import pufferlib._C  # noqa: F401

            _HIST_CPU_OP = getattr(torch.ops.pufferlib, "wosac_histogram_ll_timeseries_cpu", None)
        except (ImportError, AttributeError):
            _HIST_CPU_OP = None
    return _HIST_CPU_OP


def histogram_estimate(
    log_samples: np.ndarray,
    sim_samples: np.ndarray,
    min_val: float,
    max_val: float,
    num_bins: int,
    additive_smoothing: float,
) -> np.ndarray:
    """Computes log-likelihoods of samples based on histograms.

    Args:
        log_samples: Shape (n_agents, sample_size) - samples to evaluate
        sim_samples: Shape (n_agents, sample_size) - samples to build distribution from
        min_val: Minimum value for histogram bins
        max_val: Maximum value for histogram bins
        num_bins: Number of histogram bins
        additive_smoothing: Pseudocount for Laplace smoothing (default: 0.1)
        sanity_check: If True, plot visualization for debugging

    Returns:
        Shape (n_agents, sample_size) - log-likelihood of each log sample
        under the corresponding sim distribution
    """

    n_agents, _sample_size = sim_samples.shape

    # Clip samples to valid range
    log_samples_clipped = np.clip(log_samples, min_val, max_val)
    sim_samples_clipped = np.clip(sim_samples, min_val, max_val)

    # Create bin edges
    edges = np.linspace(min_val, max_val, num_bins + 1)

    # Vectorized exact 2D histogram matching np.histogram bin convention [left, right)
    # with closed right edge on last bin and NaN values ignored
    sim_bins = np.searchsorted(edges, sim_samples_clipped, side="right") - 1
    sim_valid = ~np.isnan(sim_samples_clipped)
    np.clip(sim_bins, 0, num_bins - 1, out=sim_bins)
    row_offsets = (np.arange(n_agents, dtype=np.int64) * num_bins)[:, None]
    flat_idx = (row_offsets + sim_bins)[sim_valid]
    sim_counts = np.bincount(flat_idx, minlength=n_agents * num_bins).reshape(n_agents, num_bins)

    # Apply smoothing and normalize to probabilities
    sim_counts = sim_counts.astype(float) + additive_smoothing
    with np.errstate(divide="ignore", invalid="ignore"):
        sim_probs = sim_counts / sim_counts.sum(axis=1, keepdims=True)

        # Find which bin each log sample belongs to (identical to np.digitize(..., right=False) - 1)
        log_bins = np.searchsorted(edges, log_samples_clipped, side="right") - 1
        np.clip(log_bins, 0, num_bins - 1, out=log_bins)

        # Get log probabilities for each sample
        agent_indices = np.arange(n_agents)[:, None]
        log_probs = np.log(sim_probs[agent_indices, log_bins])

    return log_probs


def log_likelihood_estimate_timeseries(
    log_values: np.ndarray,
    sim_values: np.ndarray,
    min_val: float,
    max_val: float,
    num_bins: int,
    additive_smoothing: float,
    treat_timesteps_independently: bool = True,
    sanity_check: bool = False,
    plot_agent_idx: int = 0,
) -> np.ndarray:
    """Computes log-likelihood estimates for time-series simulated features on a per-agent basis.

    Args:
        log_values: Shape (n_agents, 1, n_steps)
        sim_values: Shape (n_agents, n_rollouts, n_steps)
        min_val: Minimum value for histogram bins
        max_val: Maximum value for histogram bins
        num_bins: Number of histogram bins
        additive_smoothing: Pseudocount for Laplace smoothing
        treat_timesteps_independently: If True, treat each timestep independently
        sanity_check: If True, plot visualizations for debugging
        plot_agent_idx: Which agent to plot if sanity_check=True
        plot_rollouts: How many rollouts to show if sanity_check=True

    Returns:
        A tensor of shape (n_objects, n_steps) containing the log probability
        estimates of the log features under the simulated distribution of the same
        feature.
    """
    n_agents, n_rollouts, n_steps = sim_values.shape

    # Exact fast-path when rollouts are zero-stride broadcasts of a single deterministic rollout
    if n_rollouts > 1 and sim_values.strides[1] == 0 and not sanity_check:
        edges = np.linspace(min_val, max_val, num_bins + 1)
        log_2d = np.clip(log_values.reshape(n_agents, n_steps), min_val, max_val)
        sim_1 = np.clip(sim_values[:, 0, :], min_val, max_val)
        log_bins = np.searchsorted(edges, log_2d, side="right") - 1
        np.clip(log_bins, 0, num_bins - 1, out=log_bins)
        sim_bins = np.searchsorted(edges, sim_1, side="right") - 1
        np.clip(sim_bins, 0, num_bins - 1, out=sim_bins)
        sim_valid = ~np.isnan(sim_1)
        if treat_timesteps_independently:
            row_offsets = (np.arange(n_agents, dtype=np.int64) * num_bins)[:, None]
            flat_idx = (row_offsets + sim_bins)[sim_valid]
            sim_counts = np.bincount(flat_idx, minlength=n_agents * num_bins).reshape(n_agents, num_bins)
            sim_counts = (sim_counts * n_rollouts).astype(float) + additive_smoothing
            with np.errstate(divide="ignore", invalid="ignore"):
                sim_probs = sim_counts / sim_counts.sum(axis=1, keepdims=True)
                agent_indices = np.arange(n_agents)[:, None]
                return np.log(sim_probs[agent_indices, log_bins])
        # Per-timestep independent histograms where each (agent, t) has n_rollouts identical samples
        smooth_total = float(num_bins) * float(additive_smoothing)
        denom_valid = float(n_rollouts) + smooth_total
        with np.errstate(divide="ignore", invalid="ignore"):
            p_match = np.divide(float(n_rollouts) + float(additive_smoothing), denom_valid)
            p_miss = np.divide(float(additive_smoothing), denom_valid)
            p_nan = np.divide(float(additive_smoothing), smooth_total)
            probs = np.where(sim_valid, np.where(log_bins == sim_bins, p_match, p_miss), p_nan)
            return np.log(probs)

    if (
        not sanity_check
        and isinstance(log_values, np.ndarray)
        and isinstance(sim_values, np.ndarray)
        and log_values.shape == (n_agents, 1, n_steps)
        and log_values.dtype in (np.float32, np.float64)
        and sim_values.dtype in (np.float32, np.float64)
        and num_bins >= 1
    ):
        hist_op = _get_hist_cpu_op()
        if hist_op is not None:
            import torch

            return hist_op(
                torch.from_numpy(np.ascontiguousarray(log_values)),
                torch.from_numpy(np.ascontiguousarray(sim_values)),
                float(min_val),
                float(max_val),
                int(num_bins),
                float(additive_smoothing),
                bool(treat_timesteps_independently),
            ).numpy()

    if treat_timesteps_independently:
        # Ignore temporal structure: We end up with (n_agents, n_rollouts * n_steps)
        log_flat = log_values.reshape(n_agents, n_steps)
        sim_flat = sim_values.reshape(n_agents, n_rollouts * n_steps)

    else:
        # If values in time are instead to be compared per-step, reshape:
        # - `sim_values` as (n_objects * n_steps, n_rollouts)
        # - `log_values` as (n_objects * n_steps, 1)
        log_flat = log_values.reshape(n_agents * n_steps, 1)
        sim_flat = sim_values.transpose(0, 2, 1).reshape(n_agents * n_steps, n_rollouts)

    # Compute log-likelihoods
    log_probs = histogram_estimate(log_flat, sim_flat, min_val, max_val, num_bins, additive_smoothing)

    # Depending on `independent_timesteps`, the likelihoods might be flattened, so
    # reshape back to the initial `log_values` shape.
    log_probs = log_probs.reshape(n_agents, n_steps)

    # Sanity check visualization
    if sanity_check:
        _plot_histogram_sanity_check(log_flat, sim_flat, log_probs, plot_agent_idx)

    return log_probs


def bernoulli_estimate(
    log_samples: np.ndarray,
    sim_samples: np.ndarray,
    additive_smoothing: float,
) -> np.ndarray:
    """Computes log probabilities of samples based on Bernoulli distributions.

    Args:
        log_samples: Boolean array of shape (n_agents, sample_size)
        sim_samples: Boolean array of shape (n_agents, sample_size)
        additive_smoothing: Pseudocount for Laplace smoothing

    Returns:
        Shape (n_agents, sample_size) - log-likelihood of each log sample
    """
    if log_samples.dtype != bool:
        raise ValueError("log_samples must be boolean array for Bernoulli estimate")
    if sim_samples.dtype != bool:
        raise ValueError("sim_samples must be boolean array for Bernoulli estimate")

    return histogram_estimate(
        log_samples.astype(float),
        sim_samples.astype(float),
        min_val=-0.5,
        max_val=1.5,
        num_bins=2,
        additive_smoothing=additive_smoothing,
    )


def log_likelihood_estimate_scenario_level(
    log_values: np.ndarray,
    sim_values: np.ndarray,
    min_val: float,
    max_val: float,
    num_bins: int,
    additive_smoothing: float | None = None,
    use_bernoulli: bool = False,
) -> np.ndarray:
    """Computes log-likelihood estimates for scenario-level features (no time dimension).

    Args:
        log_values: Shape (n_agents,)
        sim_values: Shape (n_agents, n_rollouts)
        min_val: Minimum value for histogram bins (ignored if use_bernoulli=True)
        max_val: Maximum value for histogram bins (ignored if use_bernoulli=True)
        num_bins: Number of histogram bins (ignored if use_bernoulli=True)
        additive_smoothing: Pseudocount for Laplace smoothing
        use_bernoulli: If True, use Bernoulli estimator for boolean features

    Returns:
        Shape (n_agents,) - log-likelihood of each log feature
    """
    if log_values.ndim != 1:
        raise ValueError(f"log_values must be 1D, got shape {log_values.shape}")
    if sim_values.ndim != 2:
        raise ValueError(f"sim_values must be 2D, got shape {sim_values.shape}")

    log_values_2d = log_values[:, np.newaxis]
    sim_values_2d = sim_values

    if use_bernoulli:
        smooth = 0.001 if additive_smoothing is None else float(additive_smoothing)
        log_likelihood_2d = bernoulli_estimate(
            log_values_2d.astype(bool),
            sim_values_2d.astype(bool),
            additive_smoothing=smooth,
        )
    else:
        if additive_smoothing is None:
            raise ValueError("additive_smoothing must be provided when use_bernoulli=False")
        log_likelihood_2d = histogram_estimate(
            log_values_2d,
            sim_values_2d,
            min_val=min_val,
            max_val=max_val,
            num_bins=num_bins,
            additive_smoothing=additive_smoothing,
        )

    return log_likelihood_2d[:, 0]


def _plot_histogram_sanity_check(
    log_samples: np.ndarray,
    sim_samples: np.ndarray,
    log_probs: np.ndarray,
    idx: int,
):
    """Plot data as sanity check."""

    for agent_idx in range(log_samples.shape[0]):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        fig.suptitle(f"Histogram Log-Likelihood Sanity Check for Agent {agent_idx}")

        # Plot 1: Simulated distribution (histogram)
        axes[0].hist(sim_samples[agent_idx], density=True, alpha=0.7, color="blue")
        axes[0].set_xlabel("Value")
        axes[0].set_ylabel("Density")
        axes[0].set_title("Simulated distribution")
        axes[0].grid(alpha=0.3)

        # Plot 2: Ground-truth values overlaid on simulated
        axes[1].hist(sim_samples[agent_idx], density=True, alpha=0.5, color="blue", label="Simulated")
        axes[1].scatter(
            log_samples[agent_idx],
            np.zeros_like(log_samples[agent_idx]),
            color="green",
            marker="|",
            s=200,
            linewidths=2,
            label="Ground-truth",
            zorder=5,
        )
        axes[1].set_xlabel("Value")
        axes[1].set_ylabel("Density")
        axes[1].set_title("Ground-truth vs Simulated")
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        # Plot 3: Log-likelihood values
        axes[2].hist(log_samples[agent_idx], alpha=0.7, color="orange")
        axes[2].set_ylabel("Log-likelihood")
        axes[2].set_title("Log-likelihood of Ground-truth")
        axes[2].grid(alpha=0.3)
        axes[2].axhline(y=0, color="k", linestyle="--", alpha=0.3)

        plt.tight_layout()
        plt.savefig(f"histogram_sanity_check_agent_{agent_idx}.png")
