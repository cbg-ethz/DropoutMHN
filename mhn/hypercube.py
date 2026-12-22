"""Expected patient flows through an MHN hypercube.

Each observed patient contributes one unit distributed over histories ending at
the observed genotype. Path probabilities include observation and dropout hazards.
Display thresholds affect only the drawing.
"""

from __future__ import annotations

import argparse
import json
import warnings
import weakref
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ._hypercube_layout import (
    balanced_order,
    event_vertex_weights,
    marker_spacing,
    projection_direction,
    supplied_direction,
    validate_layout_seed,
)
from .dmhn._validation import MAX_EVENTS, binary, positive

__all__ = ["FlowPlot", "HypercubeFlows", "compute_hypercube_flows", "plot_hypercube_flows"]


def _readonly(array):
    result = np.array(array, copy=True)
    result.flags.writeable = False
    return result


def _log_prefix(model, n):
    """Log transition rates, total exit rates and genotype arrival probabilities."""
    from .model import cMHN, dMHN, oMHN

    if isinstance(model, dMHN):
        lq, _, la, lr, *_ = model._forward()
        return lq, la, lr
    if not isinstance(model, cMHN):
        raise TypeError("Expected a fitted cMHN, oMHN, or dMHN model.")
    matrix = np.asarray(model.log_theta, dtype=float)
    expected_shape = (n + int(isinstance(model, oMHN)), n)
    if matrix.shape != expected_shape or not np.all(np.isfinite(matrix)):
        raise ValueError("The model has invalid or nonfinite log parameters.")
    size = 1 << n
    lq = np.full((size, n), -np.inf)
    la = np.zeros(size)
    lr = np.full(size, -np.inf)
    lr[0] = 0.0
    for s in range(size):
        active = [j for j in range(n) if s & (1 << j)]
        log_observation = float(np.sum(matrix[n, active])) if isinstance(model, oMHN) else 0.0
        total = log_observation
        for i in range(n):
            if not s & (1 << i):
                rate = float(matrix[i, i] + np.sum(matrix[i, active]))
                lq[s, i] = rate
                total = np.logaddexp(total, rate)
        la[s] = total
        for i in range(n):
            if not s & (1 << i):
                t = s | (1 << i)
                lr[t] = np.logaddexp(lr[t], lr[s] + lq[s, i] - total)
    return lq, la, lr


@dataclass(frozen=True)
class HypercubeFlows:
    """Exact endpoint-conditioned traversal counts for a fixed fitted model.

    Integer states use mutation 0 as the least significant bit. Edge arrays have
    one row per cube edge, grouped by target state and then event index. Read-only
    arrays prevent a plot/filter operation from altering the computed flows.
    """

    events: tuple[str, ...]
    counts: np.ndarray
    source: np.ndarray
    target: np.ndarray
    event: np.ndarray
    flow: np.ndarray
    log_flow: np.ndarray
    log_predecessor_probability: np.ndarray
    log_visits: np.ndarray
    _offsets: np.ndarray

    @property
    def n_events(self):
        return len(self.events)

    @property
    def observed(self):
        return int(self.counts.sum())

    @property
    def relevant(self):
        """Structural relevance, including numerically tiny positive flows."""
        return np.isfinite(self.log_flow)

    def edge_mask(self, min_flow=1.0):
        """Threshold in expected-patient units; zero keeps all relevant edges."""
        threshold = positive(min_flow, "min_flow", zero=True)
        if threshold == 0:
            return self.relevant.copy()
        # Allow for rounding when a flow equals the threshold.
        roundoff = 8 * self.n_events * np.finfo(float).eps
        return self.relevant & (
            (self.flow >= threshold) | np.isclose(self.flow, threshold, rtol=roundoff, atol=0.0)
        )

    def coverage(self, min_flow=1.0):
        """Return transition and complete-history coverage at a given cutoff.

        The latter counts only histories for which every mutation edge is visible.
        """
        keep = self.edge_mask(min_flow)
        size = len(self.counts)
        log_good = np.full(size, -np.inf)
        log_good[0] = 0.0
        for t in range(1, size):
            sl = slice(self._offsets[t], self._offsets[t + 1])
            ids = np.arange(sl.start, sl.stop)[keep[sl]]
            if ids.size:
                terms = log_good[self.source[ids]] + self.log_predecessor_probability[ids]
                log_good[t] = np.logaddexp.reduce(terms)
        probability = np.minimum(1.0, np.exp(log_good))  # only suppress floating-point overshoot
        expected = float(np.dot(self.counts, probability))
        mutant_count = self.observed - int(self.counts[0])
        total_transitions = int(sum(int(c) * s.bit_count() for s, c in enumerate(self.counts)))
        retained = float(np.sum(self.flow[keep]))
        disconnected = np.flatnonzero((self.counts > 0) & ~np.isfinite(log_good))
        hidden_events = [
            self.events[i]
            for i in range(self.n_events)
            if np.any(self.relevant & (self.event == i)) and not np.any(keep & (self.event == i))
        ]
        return {
            "min_flow": float(min_flow),
            "observed_patients": self.observed,
            "relevant_edges": int(np.count_nonzero(self.relevant)),
            "drawn_edges": int(np.count_nonzero(keep)),
            "expected_mutation_transitions": total_transitions,
            "retained_expected_transitions": retained,
            "edge_flow_fraction": min(1.0, retained / total_transitions) if total_transitions else 1.0,
            "complete_history_fraction": min(1.0, expected / self.observed),
            "mutant_complete_history_fraction": min(
                1.0, float(np.dot(self.counts[1:], probability[1:])) / mutant_count
            )
            if mutant_count
            else None,
            "disconnected_observed_states": disconnected.tolist(),
            "disconnected_observed_patients": int(self.counts[disconnected].sum()),
            "events_without_visible_edges": hidden_events,
        }

    def to_frame(self):
        """Return a DataFrame of all edges, including zero-flow edges."""
        return pd.DataFrame(
            {
                "source": self.source,
                "target": self.target,
                "event_index": self.event,
                "event": [self.events[i] for i in self.event],
                "expected_patients": self.flow,
                "patient_probability": self.flow / self.observed,
                "log_expected_patients": self.log_flow,
                "relevant": self.relevant,
            }
        )

    def plot(self, **kwargs):
        """Plot precomputed flows. See :func:`plot_hypercube_flows` for options."""
        return _plot_flows(self, **kwargs)


def compute_hypercube_flows(model, states) -> HypercubeFlows:
    """Reconstruct all edge traversal counts from sequenced patient rows.

    Only sequenced patients contribute observed endpoints. DataFrame columns
    must match the fitted model's event names and order and may be constant.
    Runtime and memory grow exponentially, so panels are limited to 16 events.
    """
    matrix = np.asarray(getattr(model, "log_theta", None))
    if matrix.ndim != 2 or not 1 <= matrix.shape[1] <= MAX_EVENTS:
        raise ValueError(f"Hypercube flows require a model with 1..{MAX_EVENTS} events.")
    n = matrix.shape[1]
    x, input_names = binary(states, n=n)
    model_events = getattr(model, "events", None)
    if model_events is not None:
        events = tuple(model_events)
        if len(events) != n or len(set(events)) != n or any(not isinstance(e, str) or not e for e in events):
            raise ValueError("Model event names must be unique, nonempty strings.")
        if isinstance(states, pd.DataFrame) and list(states.columns) != list(events):
            raise ValueError("DataFrame mutation names/order differ from the model.")
    else:
        events = tuple(input_names)
    state_ids = x.astype(np.int64) @ (1 << np.arange(n, dtype=np.int64))
    counts = np.bincount(state_ids, minlength=1 << n)
    lq, la, lr = _log_prefix(model, n)
    if not np.all(np.isfinite(la)) or not np.all(np.isfinite(lr)):
        raise FloatingPointError("Nonfinite prefix probabilities.")

    size = 1 << n
    offsets = np.zeros(size + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([s.bit_count() for s in range(size)])
    source, target, event = (np.empty(offsets[-1], dtype=np.int64) for _ in range(3))
    log_predecessor = np.empty(offsets[-1])
    for t in range(1, size):
        begin, end = offsets[t : t + 2]
        events_t = [i for i in range(n) if t & (1 << i)]
        parents = [t ^ (1 << i) for i in events_t]
        source[begin:end], target[begin:end], event[begin:end] = parents, t, events_t
        terms = lr[parents] + lq[parents, events_t] - la[parents]
        # Downstream factors cancel when conditioning on the target state.
        log_predecessor[begin:end] = terms - np.logaddexp.reduce(terms)

    log_mass = np.full(size, -np.inf)
    positive_counts = counts > 0
    log_mass[positive_counts] = np.log(counts[positive_counts])
    log_flow = np.full(len(source), -np.inf)
    for t in range(size - 1, 0, -1):
        sl = slice(offsets[t], offsets[t + 1])
        log_flow[sl] = log_mass[t] + log_predecessor[sl]
        parents = source[sl]
        log_mass[parents] = np.logaddexp(log_mass[parents], log_flow[sl])
    flow = np.exp(log_flow)
    if not np.all(np.isfinite(flow)):
        raise FloatingPointError("Edge flows are not numerically representable.")
    return HypercubeFlows(
        events,
        *map(_readonly, (counts, source, target, event, flow, log_flow, log_predecessor, log_mass, offsets)),
    )


@dataclass(frozen=True)
class FlowPlot:
    """Plot geometry and diagnostics available on ax.mhn_hypercube."""

    flows: HypercubeFlows
    coordinates: np.ndarray
    projection: np.ndarray
    edge_mask: np.ndarray
    vertex_mask: np.ndarray
    labels: dict
    edge_scale: float
    vertex_scale: float
    min_flow: float
    draw_order: np.ndarray
    event_colors: np.ndarray
    plot_event_order: np.ndarray
    ellipse_major: np.ndarray
    ellipse_minor: np.ndarray
    event_vertex_weights: np.ndarray
    circle_diameter: float
    count_size: float
    dot_size: float
    automatically_enlarged: bool
    layout_seed: int
    supplied_projection: bool
    _axes: object = field(repr=False, compare=False)

    def report(self):
        from matplotlib.colors import to_hex

        result = self.flows.coverage(self.min_flow)
        visible_events = np.unique(self.flows.event[self.draw_order])
        thin_first = np.all(np.diff(self.flows.flow[self.draw_order]) >= 0)
        result.update(
            {
                "events": list(self.flows.events),
                "projection": self.projection.tolist(),
                "orientation": "top-to-bottom",
                "event_colors": {
                    name: to_hex(color, keep_alpha=True)
                    for name, color in zip(self.flows.events, self.event_colors)
                },
                "legend_events": [self.flows.events[i] for i in visible_events],
                "edge_draw_order": self.draw_order.tolist(),
                "edge_painter_order": "thinner-first; thicker-on-top" if thin_first else "supplied",
                "edge_scale_points_per_expected_patient": self.edge_scale,
                "observed_marker": "circle",
                "circle_diameter_points": self.circle_diameter,
                "observed_circle_diameters_points": self.ellipse_major[self.flows.counts > 0].tolist(),
                "count_font_size_points": self.count_size,
                "dot_size": self.dot_size,
                "event_balance_source": "empirical_vertex_counts",
                "event_vertex_weights": self.event_vertex_weights.tolist(),
                "event_balance_formula": "w_i = sum_s count_s * s_i",
                "layout_seed": self.layout_seed,
                "projection_source": "supplied" if self.supplied_projection else "seeded_search",
                "layout_objective": "numbered-marker spacing first; empirical-weight centering is soft",
                "frequency_order_is_constraint": False,
                "empirical_event_priority": [
                    self.flows.events[i] for i in balanced_order(self.event_vertex_weights)
                ],
                "individual_vertices_moved": False,
                "automatically_enlarged": self.automatically_enlarged,
                "drawn_vertices": int(self.vertex_mask.sum()),
                "plot_event_order": [self.flows.events[i] for i in self.plot_event_order],
                "label_edges": {
                    str(i): {"source": int(value[0]), "target": int(value[1])} for i, value in self.labels.items()
                },
            }
        )
        ax = self._axes()
        if ax is not None:
            # Apply any pending resize before measuring the circles.
            ax.figure.draw_without_rendering()
            result.update(
                marker_spacing(
                    self.coordinates, self.vertex_mask, self.flows.counts, self.ellipse_major, self.dot_size, ax
                )
            )
            result["figure_size_inches"] = ax.figure.get_size_inches().tolist()
        return result


def _count_circle_diameters(fig, renderer, counts, fontsize, minimum):
    """Per-vertex point diameters sized only to contain the count labels."""
    from matplotlib.text import Text

    counts = np.asarray(counts, dtype=int)
    diameters = np.zeros(len(counts), dtype=float)
    cache = {}
    for state in np.flatnonzero(counts > 0):
        count = int(counts[state])
        if count not in cache:
            text = Text(
                0, 0, str(count), fontsize=fontsize, ha="center", va="center", parse_math=False, usetex=False
            )
            text.set_figure(fig)
            bbox = text.get_window_extent(renderer=renderer)
            cache[count] = max(
                float(minimum), np.hypot(bbox.width, bbox.height) / renderer.points_to_pixels(1.0) + 4.0
            )
        diameters[state] = cache[count]
    return diameters


def _set_projected_limits(ax, coordinates, visible):
    positions = coordinates[visible]
    low, high = positions.min(axis=0), positions.max(axis=0)
    span = np.maximum(high - low, [0.5, 0.5])
    pad = 0.15 * span
    ax.set_xlim(low[0] - pad[0], high[0] + pad[0])
    ax.set_ylim(low[1] - pad[1], high[1] + pad[1])


def _warn_spacing(stats):
    if not stats["screen_preserves_orthographic_aspect"]:
        warnings.warn("Use ax.set_aspect('equal') to preserve the hypercube layout.", stacklevel=4)
    if stats["numbered_vertex_overlap_count"]:
        factor = 1.05 * stats["suggested_uniform_enlargement"]
        warnings.warn(
            f"Numbered circles overlap. Increase both figure dimensions by about {factor:.2f}x.", stacklevel=4
        )


def _add_spacing_guard(ax, info):
    """Recheck spacing after a resize or export."""
    from matplotlib.artist import Artist

    class SpacingGuard(Artist):
        def __init__(self):
            super().__init__()
            self._last_key = None
            self.set_gid("mhn-flow-spacing-check")
            self.set_zorder(20)
            self.set_in_layout(False)

        def draw(self, renderer):
            stats = marker_spacing(
                info.coordinates,
                info.vertex_mask,
                info.flows.counts,
                info.ellipse_major,
                info.dot_size,
                ax,
                renderer.points_to_pixels(1.0),
            )
            key = (
                stats["numbered_vertex_overlap_count"],
                stats["screen_preserves_orthographic_aspect"],
                round(stats["suggested_uniform_enlargement"], 2),
            )
            if key != self._last_key:
                _warn_spacing(stats)
                self._last_key = key
            self.stale = False

    guard = SpacingGuard()
    ax.add_artist(guard)
    return guard


def _event_palette(events, supplied=None):
    """Assign a color to every event before applying the flow cutoff."""
    from collections.abc import Mapping

    from matplotlib import colormaps
    from matplotlib.colors import to_rgba_array

    n = len(events)
    if supplied is None:
        specs = colormaps["tab10" if n <= 10 else "tab20"].colors[:n]
    elif isinstance(supplied, Mapping):
        if set(supplied) != set(events):
            raise ValueError("event_colors must map every model event name, with no extra names.")
        specs = [supplied[name] for name in events]
    else:
        specs = supplied
    try:
        colors = to_rgba_array(specs)
    except (TypeError, ValueError) as exc:
        raise ValueError("event_colors must contain valid Matplotlib colors.") from exc
    if colors.shape != (n, 4) or not np.isfinite(colors).all() or np.any(colors[:, 3] <= 0):
        raise ValueError("event_colors must contain one nontransparent color per model event.")
    if len(np.unique(colors[:, :3], axis=0)) != n:
        raise ValueError("event_colors must use distinct colors for distinct events.")
    return colors


def _add_event_legend(ax, graph, colors, visible_events, label_size):
    """Show a color key for the events with visible edges."""
    from matplotlib.lines import Line2D

    if not visible_events:
        # Reusing axes must not leave a stale legend from an earlier flow plot.
        old = ax.get_legend()
        if old is not None and old.get_gid() == "mhn-flow-event-legend":
            old.remove()
        return None
    handles = [Line2D([], [], color=colors[i], linewidth=3.0, solid_capstyle="butt") for i in visible_events]
    legend = ax.legend(
        handles=handles,
        labels=[graph.events[i] for i in visible_events],
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        borderaxespad=0,
        frameon=False,
        fontsize=label_size,
        handlelength=2.2,
        handletextpad=0.7,
        labelspacing=0.6,
    )
    legend.set_gid("mhn-flow-event-legend")
    legend.set_in_layout(True)
    for text in legend.get_texts():
        text.set_parse_math(False)
        text.set_usetex(False)
    return legend


def _draw_vertices(ax, coordinates, visible, counts, diameters, dot_size, label_size):
    """Mark observed genotypes with counts and intermediate states with dots."""
    from matplotlib.offsetbox import AnnotationBbox, DrawingArea
    from matplotlib.patches import Circle
    from matplotlib.text import Text

    intermediate = visible & (counts == 0)
    dots = ax.scatter(
        *coordinates[intermediate].T, s=dot_size, c="black", marker="o", linewidths=0, zorder=2, label="_nolegend_"
    )
    dots.set_gid("mhn-flow-intermediate")
    for state in np.flatnonzero(counts > 0):
        diameter = float(diameters[state])
        area = DrawingArea(diameter, diameter, 0, 0, clip=False)
        patch = Circle(
            (diameter / 2, diameter / 2), diameter / 2, facecolor="white", edgecolor="black", linewidth=0.7
        )
        patch.set_gid(f"mhn-flow-circle-{state}")
        area.add_artist(patch)
        text = Text(
            diameter / 2,
            diameter / 2,
            str(int(counts[state])),
            ha="center",
            va="center",
            fontsize=label_size,
            color="black",
            parse_math=False,
            usetex=False,
        )
        text.set_gid(f"mhn-flow-count-{state}")
        area.add_artist(text)
        annotation = AnnotationBbox(
            area, coordinates[state], xycoords="data", frameon=False, box_alignment=(0.5, 0.5), pad=0, zorder=3
        )
        annotation.set_gid(f"mhn-flow-observed-{state}")
        # Keep marker extents out of constrained layout to avoid resize feedback.
        annotation.set_in_layout(False)
        ax.add_artist(annotation)


def _plot_flows(
    graph,
    *,
    min_flow=1.0,
    vertex_scale=12.0,
    edge_scale=0.12,
    dot_size=6.0,
    label_size=9.0,
    vertical_weights=None,
    event_colors=None,
    ellipse_aspect=None,
    layout_seed=1729,
    ax=None,
    draw_order=None,
):
    """Draw the graph using an optional shared edge order for static plots and animations."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    min_flow = positive(min_flow, "min_flow", zero=True)
    vertex_scale = positive(vertex_scale, "vertex_scale")
    edge_scale = positive(edge_scale, "edge_scale")
    dot_size = positive(dot_size, "dot_size")
    label_size = positive(label_size, "label_size")
    layout_seed = validate_layout_seed(layout_seed)
    if ellipse_aspect is not None:
        positive(ellipse_aspect, "ellipse_aspect")
        warnings.warn(
            "ellipse_aspect is ignored. Observed genotypes use circles.", DeprecationWarning, stacklevel=3
        )
    colors = _event_palette(graph.events, event_colors)
    keep = graph.edge_mask(min_flow)
    ids = np.flatnonzero(keep)
    if draw_order is None:
        draw_order = ids[np.argsort(graph.flow[ids], kind="stable")]
    else:
        draw_order = np.asarray(draw_order)
        if (
            draw_order.ndim != 1
            or draw_order.dtype.kind not in "iu"
            or not np.array_equal(np.sort(draw_order), ids)
        ):
            raise ValueError("The saved edge order does not match the visible hypercube edges.")
    visible = graph.counts > 0
    visible[0] = True
    visible[graph.source[keep]] = True
    visible[graph.target[keep]] = True
    bits = ((np.arange(len(graph.counts))[:, None] >> np.arange(graph.n_events)) & 1).astype(float)
    owns_figure = ax is None
    if owns_figure:
        fig, ax = plt.subplots(figsize=(10, 10), layout="constrained")
        fig.get_layout_engine().set(w_pad=0.15)
    if ax.get_xscale() != "linear" or ax.get_yscale() != "linear":
        raise ValueError("The hypercube requires linear axes.")
    fig = ax.figure
    initial_inches = fig.get_size_inches().copy()
    ax.set_aspect("equal", adjustable="box", anchor="W")
    ax.set_axis_off()
    # Reserve legend space before selecting the projection.
    visible_events = np.unique(graph.event[keep]).tolist()
    _add_event_legend(ax, graph, colors, visible_events, label_size)
    root_span = max(0.5, np.sqrt(graph.n_events))
    ax.set_xlim(-root_span / 2, root_span / 2)
    ax.set_ylim(-root_span / 2, root_span / 2)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer() if hasattr(fig.canvas, "get_renderer") else fig._get_renderer()
    diameters = _count_circle_diameters(fig, renderer, graph.counts, label_size, vertex_scale)
    if vertical_weights is not None:
        a = supplied_direction(vertical_weights, graph.n_events, bits, visible)
    else:
        radii = np.where(graph.counts > 0, (diameters + 0.7) / 2, np.sqrt(dot_size) / 2)
        available = np.array(ax.get_position(original=True).size) * fig.get_size_inches() * 72
        a = projection_direction(bits, visible, graph.counts, radii, available, layout_seed=layout_seed)
    permutation = np.argsort(np.abs(a), kind="stable")
    projection = np.vstack([a, -np.ones(graph.n_events) / np.sqrt(graph.n_events)])
    coordinates = (bits - 0.5) @ projection.T
    _set_projected_limits(ax, coordinates, visible)

    widths = edge_scale * graph.flow[draw_order]
    segments = np.stack([coordinates[graph.source[draw_order]], coordinates[graph.target[draw_order]]], axis=1)
    lines = LineCollection(
        segments,
        colors=colors[graph.event[draw_order]],
        linewidths=widths,
        zorder=1,
        capstyle="butt",
        label="_nolegend_",
    )
    lines.set_gid("mhn-flow-edges")
    ax.add_collection(lines)
    _draw_vertices(ax, coordinates, visible, graph.counts, diameters, dot_size, label_size)

    # Enlarge only figures that we created, preserving the aspect ratio.
    for _ in range(4):
        fig.canvas.draw()
        stats = marker_spacing(coordinates, visible, graph.counts, diameters, dot_size, ax)
        if stats["suggested_uniform_enlargement"] <= 1.001 or not owns_figure:
            break
        now = fig.get_size_inches()
        factor = min(1.05 * stats["suggested_uniform_enlargement"], 36.0 / max(now))
        if factor <= 1.001:
            break
        fig.set_size_inches(now * factor, forward=True)
    fig.canvas.draw()
    sizes = _readonly(diameters)
    info = FlowPlot(
        flows=graph,
        coordinates=_readonly(coordinates),
        projection=_readonly(projection),
        edge_mask=_readonly(keep),
        vertex_mask=_readonly(visible),
        labels={},
        edge_scale=edge_scale,
        vertex_scale=vertex_scale,
        min_flow=min_flow,
        draw_order=_readonly(draw_order),
        event_colors=_readonly(colors),
        plot_event_order=_readonly(permutation),
        ellipse_major=sizes,
        ellipse_minor=sizes,
        event_vertex_weights=_readonly(event_vertex_weights(graph.counts, bits)),
        circle_diameter=vertex_scale,
        count_size=label_size,
        dot_size=dot_size,
        automatically_enlarged=bool(np.any(fig.get_size_inches() > initial_inches + 1e-6)),
        layout_seed=layout_seed,
        supplied_projection=vertical_weights is not None,
        _axes=weakref.ref(ax),
    )
    ax.mhn_hypercube = info
    _add_spacing_guard(ax, info)
    fig.canvas.draw()
    if min_flow > 0 and graph.coverage(min_flow)["disconnected_observed_states"]:
        warnings.warn(
            "The cutoff disconnects observed genotypes. Lower min_flow to show more edges.", stacklevel=3
        )
    return ax


def plot_hypercube_flows(
    model,
    states,
    *,
    min_flow=1.0,
    vertex_scale=12.0,
    edge_scale=0.12,
    dot_size=6.0,
    label_size=9.0,
    vertical_weights=None,
    event_colors=None,
    ellipse_aspect=None,
    layout_seed=1729,
    ax=None,
):
    """Plot expected patient traversals of each mutation edge.

    Each layer adds one mutation. Numbered circles show observed genotype counts.
    Dots mark unobserved intermediate states. Edges are colored by event, with
    thicker edges drawn last.

    Args:
        model: Fitted cMHN, oMHN or dMHN.
        states: Binary sequenced-patient rows in model column order.
        min_flow: Minimum expected patient count for a visible edge. Use zero
            for all relevant edges. Filtering preserves the remaining widths.
        vertex_scale: Minimum diameter of numbered circles in points. Each
            circle expands to fit its label.
        edge_scale: Line width in points per expected patient.
        dot_size: Intermediate marker area in points squared.
        label_size: Font size in points for counts and the legend.
        vertical_weights: Lateral projection weights in model order. Reuse
            ax.mhn_hypercube.projection[0] to repeat a layout. By default, a
            seeded search prioritizes spacing and centers frequent events.
        event_colors: One distinct color per event as a sequence or a mapping
            from event names. Defaults to tab10 or tab20, depending on panel size.
        ellipse_aspect: Deprecated and ignored.
        layout_seed: Seed for the projection search.
        ax: Existing Matplotlib axes. If omitted, the figure starts at 10 by
            10 inches and can grow to 36 by 36 inches to separate count labels.

    Returns:
        Matplotlib axes. Call ax.mhn_hypercube.report() for coverage and layout
        diagnostics.
    """
    return compute_hypercube_flows(model, states).plot(
        min_flow=min_flow,
        vertex_scale=vertex_scale,
        edge_scale=edge_scale,
        dot_size=dot_size,
        label_size=label_size,
        vertical_weights=vertical_weights,
        event_colors=event_colors,
        ellipse_aspect=ellipse_aspect,
        layout_seed=layout_seed,
        ax=ax,
    )


def main(argv=None):
    """Plot patient flows for a saved dMHN."""
    parser = argparse.ArgumentParser(
        description=main.__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("model", type=Path, help="Saved dMHN model")
    parser.add_argument("data", type=Path, help="Binary CSV in model column order")
    parser.add_argument("--output", type=Path, default=Path("hypercube_flows.svg"), help="Output SVG or PNG")
    parser.add_argument("--min-flow", type=float, default=1.0, help="Minimum expected count per edge")
    parser.add_argument("--vertex-scale", type=float, default=12.0, help="Minimum circle diameter in points")
    parser.add_argument("--edge-scale", type=float, default=0.12, help="Edge width in points per patient")
    parser.add_argument("--label-size", type=float, default=9.0, help="Font size in points")
    parser.add_argument("--layout-seed", type=int, default=1729, help="Layout seed")
    parser.add_argument(
        "--figsize", nargs=2, type=float, metavar=("WIDTH", "HEIGHT"), help="Figure width and height in inches"
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    output = args.output
    report_path = output.with_suffix(".meta.json")
    if output.suffix.lower() not in {".svg", ".png"}:
        parser.error("--output must end in .svg or .png.")
    if not args.overwrite and (output.exists() or report_path.exists()):
        parser.error("The output or metadata already exists. Use a new name or --overwrite.")
    protected_inputs = {args.model.resolve(), args.data.resolve()}
    if args.model.suffix.lower() == ".csv":
        protected_inputs.add(args.model.with_suffix(".meta.json").resolve())
    if any(p.resolve() in protected_inputs for p in (output, report_path)):
        parser.error("Output would overwrite an input file.")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .model import dMHN

    fig = None
    try:
        model = dMHN.load(args.model)
        data = pd.read_csv(args.data)
        given_ax = None
        if args.figsize is not None:
            width, height = [positive(v, "figsize") for v in args.figsize]
            fig, given_ax = plt.subplots(figsize=(width, height), layout="constrained")
        ax = model.plot_hypercube_flows(
            data,
            min_flow=args.min_flow,
            vertex_scale=args.vertex_scale,
            edge_scale=args.edge_scale,
            label_size=args.label_size,
            layout_seed=args.layout_seed,
            ax=given_ax,
        )
        fig = ax.figure
        output.parent.mkdir(parents=True, exist_ok=True)
        # Keep SVG labels editable.
        with matplotlib.rc_context({"svg.fonttype": "none"}):
            fig.savefig(output, dpi=240, bbox_inches="tight", pad_inches=0.08)
        report = ax.mhn_hypercube.report()
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (ValueError, TypeError, OSError, FloatingPointError) as exc:
        parser.error(str(exc))
    finally:
        if fig is not None:
            plt.close(fig)
    print(f"Saved {output} and {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
