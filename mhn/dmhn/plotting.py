"""Posterior plots for dMHN models."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

from ._validation import binary, integer


def _canvas(
    effects,
    bases,
    events,
    *,
    figsize=None,
    cmap="RdBu_r",
    base_cmap="Greens",
    limits=None,
    base_limits=None,
    effect_label="Log rate multiplier",
    base_label="Log base rate",
):
    """Draw log base rates and effects on separate scales with aligned rows."""
    n = len(events)
    effects = np.asarray(effects, dtype=float).copy()
    bases = np.asarray(bases, dtype=float)
    tiles = effects.shape[1] // n
    for i in range(n):
        effects[i, i * tiles : (i + 1) * tiles] = np.nan
    if limits is None:
        finite = effects[np.isfinite(effects)]
        vmax = max(0.1, float(np.max(np.abs(finite)))) if finite.size else 1.0
        limits = (-vmax, vmax)
    if base_limits is None:
        lo, hi = float(np.min(bases)), float(np.max(bases))
        base_limits = (lo - 0.5, hi + 0.5) if lo == hi else (lo, hi)
    fig = plt.figure(figsize=figsize or (max(6.5, 0.67 * n + 2.8), max(4.5, 0.6 * n + 1.7)), layout="constrained")
    grid = fig.add_gridspec(1, 2, width_ratios=[1, n], wspace=0.13)
    a0, a1 = fig.add_subplot(grid[0]), fig.add_subplot(grid[1])
    im0 = a0.imshow(
        bases,
        extent=(-0.5, 0.5, n + 0.5, -0.5),
        aspect="auto",
        cmap=base_cmap,
        norm=Normalize(*base_limits),
        interpolation="nearest",
    )
    im1 = a1.imshow(
        np.ma.masked_invalid(effects),
        extent=(-0.5, n - 0.5, n + 0.5, -0.5),
        aspect="auto",
        cmap=cmap,
        norm=Normalize(*limits),
        interpolation="nearest",
    )
    a0.set_yticks(range(n + 1), events + ["Dropout"])
    a0.set_xticks([0], ["Base rate"])
    a1.set_yticks([])
    a1.set_xticks(range(n), events, rotation=60, ha="right")
    for ax, width in [(a0, 1), (a1, n)]:
        ax.set_xticks(np.arange(-0.5, width, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n + 1, 1), minor=True)
        ax.grid(which="minor", linewidth=0.5, alpha=0.5)
        ax.tick_params(which="minor", length=0)
    cb0 = fig.colorbar(im0, ax=a0, location="bottom", fraction=0.07, pad=0.12, aspect=5, label=base_label)
    cb0.set_ticks([base_limits[0], base_limits[1]])
    cb0.ax.tick_params(labelsize=8)
    fig.colorbar(im1, ax=a1, location="bottom", fraction=0.07, pad=0.12, label=effect_label)
    return fig, (a0, a1)


def plot_posterior_matrix(posterior, *, interval=0.9, subdivisions=100, figsize=None, show_title=True, **kwargs):
    """Show posterior quantiles from left to right within each matrix cell."""
    if not 0 < interval < 1:
        raise ValueError("interval must lie between zero and one.")
    subdivisions = integer(subdivisions, "subdivisions", 2)
    n = posterior.n_events
    samples = posterior.log_theta.reshape(-1, n + 1, n)
    q = np.linspace((1 - interval) / 2, 1 - (1 - interval) / 2, subdivisions)
    quantiles = np.quantile(samples, q, axis=0)
    # Reuse the diagonal quantiles for the base column, plus the separate dropout base rate.
    diagonal = np.diagonal(quantiles, axis1=1, axis2=2)
    bases = np.column_stack((diagonal, np.quantile(posterior.log_delta0, q))).T
    effects = quantiles.transpose(1, 2, 0).reshape(n + 1, n * subdivisions)
    fig, axes = _canvas(effects, bases, posterior.events, figsize=figsize, **kwargs)
    if show_title:
        fig.suptitle(f"dMHN {interval:.0%} posterior intervals")
    return fig, axes


def plot_posterior_dispersion(posterior, *, figsize=None):
    """Plot posterior standard deviations of log parameters."""
    n = posterior.n_events
    samples = posterior.log_theta.reshape(-1, n + 1, n)
    effects = samples.std(axis=0, ddof=1)
    bases = np.r_[np.diag(effects[:n]), posterior.log_delta0.std(ddof=1)][:, None]
    maximum = max(float(effects.max()), float(bases.max()), 1e-6)
    fig, axes = _canvas(
        effects,
        bases,
        posterior.events,
        figsize=figsize,
        cmap="Greys",
        base_cmap="Greys",
        limits=(0, maximum),
        base_limits=(0, maximum),
        effect_label="Posterior SD of log effect",
        base_label="SD of log base rate",
    )
    fig.suptitle("dMHN posterior dispersion")
    return fig, axes


def plot_trace(posterior, *, parameter="log_delta0", ax=None):
    """Plot retained draws for each chain."""
    try:
        j = posterior.parameter_names.index(parameter)
    except ValueError as exc:
        raise ValueError(f"Unknown parameter {parameter!r}. See posterior.parameter_names.") from exc
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    else:
        fig = ax.figure
    for k, chain in enumerate(posterior.samples[:, :, j]):
        ax.plot(chain, linewidth=0.6, label=f"Chain {k + 1}")
    ax.set(xlabel="Retained draw", ylabel=parameter)
    ax.legend()
    return fig, ax


def plot_dropout_base(posterior, *, logarithmic=True, ax=None):
    """Plot the posterior density of the dropout base rate."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    else:
        fig = ax.figure
    values = posterior.log_delta0.ravel()
    if not logarithmic:
        values = np.exp(values)
    ax.hist(values, bins=40, density=True)
    ax.set(xlabel="Log dropout base rate" if logarithmic else "Dropout base rate", ylabel="Posterior density")
    return fig, ax


def plot_temporal_positions(posterior, *, max_draws=100, trajectories_per_draw=1000, bins=10, random_state=0):
    """Plot each event's acquisition time relative to observation."""
    edges, curves = posterior.temporal_positions(
        max_draws=max_draws, trajectories_per_draw=trajectories_per_draw, bins=bins, random_state=random_state
    )
    result = {}
    for j, event in enumerate(posterior.events):
        fig, ax = plt.subplots(figsize=(5.5, 3.8), layout="constrained")
        c = curves[:, j]
        valid = np.all(np.isfinite(c), axis=1)
        if not np.any(valid):
            ax.text(0.5, 0.5, "No occurrences in simulated trajectories", ha="center", transform=ax.transAxes)
        else:
            lo, median, hi = np.quantile(c[valid], [0.05, 0.5, 0.95], axis=0)
            ax.stairs(median, edges, label="Posterior median")
            x = np.repeat(edges, 2)[1:-1]
            ax.fill_between(x, np.repeat(lo, 2), np.repeat(hi, 2), alpha=0.2, label="90% interval")
            ax.legend()
        ax.set(
            title=event,
            xlabel="Relative acquisition time (observation = 1)",
            ylabel="Probability per time bin",
            xlim=(0, 1),
        )
        result[event] = (fig, ax)
    return result


def plot_mutation_risks(
    posterior, states, event, *, time_horizon=1.0, stop_at_dropout=False, max_draws=100, random_state=0, ax=None
):
    """Plot predicted acquisition probabilities and 90% posterior intervals."""
    j = posterior.events.index(event) if isinstance(event, str) else integer(event, "event")
    if j >= posterior.n_events:
        raise ValueError("Unknown mutation index.")
    x, _ = binary(states, n=posterior.n_events)
    x = x[x[:, j] == 0]
    if not len(x):
        raise ValueError("No patients without this mutation are available.")
    risks = posterior.mutation_risks(
        x, time_horizon, stop_at_dropout=stop_at_dropout, max_draws=max_draws, random_state=random_state
    )[:, :, j]
    lo, median, hi = np.quantile(risks, [0.05, 0.5, 0.95], axis=0)
    order = np.argsort(median)
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    else:
        fig = ax.figure
    ax.plot(median[order], label="Median")
    ax.fill_between(np.arange(len(x)), lo[order], hi[order], alpha=0.2, label="90% interval")
    qualifier = "before dropout" if stop_at_dropout else "including after dropout"
    ax.set(
        title=f"{posterior.events[j]}, horizon {time_horizon:g} ({qualifier})",
        xlabel="Mutation-negative patients, sorted by median risk",
        ylabel="Model-predicted acquisition probability",
        ylim=(0, 1),
    )
    ax.legend()
    return fig, ax
