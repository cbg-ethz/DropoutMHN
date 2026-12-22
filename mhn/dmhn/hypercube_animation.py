"""Render posterior edge flows on one fixed orthographic hypercube.

A closed tour groups frames by Hellinger distance between normalized flows.
All retained draws contribute to the mean flow that determines edge layering.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import warnings
from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .._hypercube_layout import (
    saved_projection,
    supplied_direction,
    validate_layout_seed,
)
from ..hypercube import _event_palette, _readonly
from ._hypercube_animation_flows import (
    FlowSamples,
    collect_flow_samples,
    hellinger_features,
)
from ._validation import binary, integer
from .animation import (
    _check_playback,
    _frame_metadata,
    _output_path,
    _positive_number,
    _print_result,
    _save_animation,
    _select_draws,
    _stream_gif,
    _timing,
    _tour,
    _tour_starts,
    _validated_samples,
)

__all__ = ["animate_hypercube"]


@dataclass(frozen=True)
class _AnimationPlan:
    flows: FlowSamples
    selected_indices: np.ndarray
    selected_parameters: np.ndarray
    tour_order: np.ndarray
    tour_report: dict
    # Indices into relevant_ids, sorted by increasing posterior mean flow.
    painter_order: np.ndarray
    source_shape: tuple
    data_sha256: str


def _validated_inputs(posterior, states, n_frames):
    samples, events = _validated_samples(posterior, n_frames)
    x, _ = binary(states, n=len(events))
    if isinstance(states, pd.DataFrame) and list(states.columns) != events:
        raise ValueError(
            "DataFrame mutation names/order differ from the posterior; align columns explicitly."
        )
    if not np.any(x):
        raise ValueError(
            "All sequenced patients are wild type: there are no mutation-edge flows "
            "to normalize for Hellinger distance. Use the static hypercube plot."
        )
    return samples, events, x


def _flow_tour(flows, rng):
    features = hellinger_features(flows.selected_log_flows, flows.total_transitions)
    order, stats = _tour(features, rng)
    stats["distance"] = "Hellinger distance on full normalized empirical-patient edge flows"
    stats["formula"] = "H(a,b) = ||sqrt(F_a/T)-sqrt(F_b/T)||_2 / sqrt(2); T = sum_y c_y |y|"
    stats["normalizing_total_transitions"] = flows.total_transitions
    stats["cutoff"] = 0.0
    stats["distribution_interpretation"] = "mutation-edge usage, not complete-history probabilities"
    if stats["largest_jump"] <= 1e-13:
        warnings.warn(
            "The selected draws have effectively identical conditional edge flows. "
            "The hypercube will appear static.",
            UserWarning,
            stacklevel=4,
        )
    return order, stats


def _prepare_plan(
    samples, events, x, n_frames, rng, progress=None, *, vertical_weights=None, by_parameters=False
):
    from ..hypercube import compute_hypercube_flows
    from .model import dMHN

    selected, vectors = _select_draws(samples, n_frames, rng)
    n = len(events)
    first = dMHN(vectors[0, :-1].reshape(n + 1, n), vectors[0, -1], events)
    graph = compute_hypercube_flows(first, x)
    if vertical_weights is not None:
        # Validate the projection on the same vertices the zero-cutoff plot uses.
        bits = ((np.arange(len(graph.counts))[:, None] >> np.arange(n)) & 1).astype(float)
        visible = graph.counts > 0
        visible[graph.source[graph.relevant]] = True
        supplied_direction(vertical_weights, n, bits, visible)

    flows = collect_flow_samples(samples, selected, graph, progress=progress)
    if by_parameters:
        if np.all(flows.selected_log_flows == flows.selected_log_flows[0]):
            warnings.warn(
                "The selected draws have identical conditional edge flows. The hypercube will appear static.",
                UserWarning,
                stacklevel=3,
            )
        # Reserve the flow tour's random starts to preserve seeded frame order
        # without computing and discarding a second quadratic tour.
        _tour_starts(n_frames, rng)
        order, stats = _tour(vectors, rng)
        stats["parameterization"] = "row-major (n+1,n) log_theta followed by log_delta0"
        stats["frame_content"] = "the hypercube panel shows empirical flows for the same stored draw"
    else:
        order, stats = _flow_tour(flows, rng)
    painter = np.argsort(flows.mean_log_flows, kind="stable")
    return _AnimationPlan(
        flows,
        _readonly(selected),
        _readonly(vectors),
        _readonly(order),
        stats,
        _readonly(painter),
        tuple(samples.shape),
        hashlib.sha256(graph.counts.astype("<i8").tobytes()).hexdigest(),
    )


class _FixedHypercubeCanvas:
    """Freeze vertices and edge layering, then update widths for each draw."""

    def __init__(
        self,
        plan,
        *,
        dpi,
        layout_seed,
        vertex_scale,
        edge_scale,
        dot_size,
        label_size,
        vertical_weights,
        event_colors,
        figsize,
    ):
        import matplotlib
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        self.plan = plan
        self.figure = None
        graph = plan.flows.graph
        self.edge_ids = plan.flows.relevant_ids[plan.painter_order]
        given_ax = None
        try:
            with (
                plt.ioff(),
                matplotlib.rc_context(
                    {"figure.dpi": dpi, "figure.facecolor": "white", "axes.facecolor": "white"}
                ),
            ):
                if figsize is not None:
                    fig, given_ax = plt.subplots(figsize=figsize, layout="constrained")
                    self.figure = fig
                    FigureCanvasAgg(fig)
                ax = graph.plot(
                    min_flow=0.0,
                    vertex_scale=vertex_scale,
                    edge_scale=edge_scale,
                    dot_size=dot_size,
                    label_size=label_size,
                    vertical_weights=vertical_weights,
                    event_colors=event_colors,
                    layout_seed=layout_seed,
                    draw_order=self.edge_ids,
                    ax=given_ax,
                )
                self.axes = ax
                self.figure = ax.figure
                if not isinstance(self.figure.canvas, FigureCanvasAgg):
                    FigureCanvasAgg(self.figure)
                self.figure.set_dpi(dpi)
                self.figure.canvas.draw()
            info = ax.mhn_hypercube
            # Fix geometry after the one initial layout/automatic enlargement.
            # 'none' (rather than None) also overrides rcParams auto-layout flags.
            self.figure.set_layout_engine("none")
            ax.set_autoscale_on(False)
            self.line_collection = next(c for c in ax.collections if c.get_gid() == "mhn-flow-edges")
            self.edge_scale = edge_scale
            self.line_collection.set_linewidth(edge_scale * plan.flows.mean_flows[plan.painter_order])
            self.figure.canvas.draw()
            self.pixel_size = list(self.figure.canvas.get_width_height())
            if np.prod(self.pixel_size, dtype=float) > 25_000_000:
                raise ValueError(
                    "Animation exceeds 25 million pixels per frame. Reduce dpi or give "
                    "a smaller figsize (which may require smaller labels)."
                )
            self.palette_colors = info.event_colors.copy()
            base_report = info.report()
            base_report.update(
                {
                    "min_flow": 0.0,
                    "edge_draw_order": self.edge_ids.tolist(),
                    "edge_painter_order": "increasing posterior mean flow; fixed across ALL frames",
                    "edge_order_mean_scope": "all retained posterior draw indices",
                    "edge_order_mean_draw_count": plan.flows.mean_draw_count,
                    "coordinates": info.coordinates.tolist(),
                    "vertex_mask": info.vertex_mask.tolist(),
                    "figure_size_inches": self.figure.get_size_inches().tolist(),
                    "axes_position": list(ax.get_position().bounds),
                    "xlim": list(ax.get_xlim()),
                    "ylim": list(ax.get_ylim()),
                    "pixel_size": self.pixel_size,
                    "layout_fixed_across_frames": True,
                    "circle_sizes_fixed_across_frames": True,
                    "width_scaling": "one fixed edge_scale times raw expected traversal count",
                }
            )
            self.layout_report = base_report
            self._geometry = self._geometry_key()
        except BaseException:
            if self.figure is not None:
                plt.close(self.figure)
            raise

    def _geometry_key(self):
        ax = self.axes
        return (
            tuple(self.figure.canvas.get_width_height()),
            tuple(ax.get_position().bounds),
            tuple(ax.get_xlim()),
            tuple(ax.get_ylim()),
        )

    def draw_sample(self, selected_position):
        """Return the current Agg RGB view, without copying or retaining frames."""
        flows = np.exp(self.plan.flows.selected_log_flows[selected_position, self.plan.painter_order])
        self.line_collection.set_linewidth(self.edge_scale * flows)
        self.figure.canvas.draw()
        if self._geometry_key() != self._geometry:
            raise RuntimeError("The fixed animation geometry changed during rendering.")
        return np.asarray(self.figure.canvas.buffer_rgba())[:, :, :3]

    def close(self):
        import matplotlib.pyplot as plt

        if self.figure is not None:
            plt.close(self.figure)


def _fixed_palette(event_colors):
    """One event palette plus antialias-to-white ramps and grays for every frame."""
    from PIL import Image

    colors = np.asarray(event_colors)
    rgb = colors[:, :3] * colors[:, 3, None] + (1.0 - colors[:, 3, None])
    levels = max(2, (256 - 32) // len(colors))
    weights = np.linspace(1.0, 0.0, levels)[:, None]
    entries = np.vstack(
        [c * (1.0 - weights) + weights for c in rgb]
        + [np.repeat(np.linspace(0.0, 1.0, 32)[:, None], 3, axis=1)]
    )
    entries = np.rint(255 * entries).astype(np.uint8)
    entries = np.vstack([entries, np.full((256 - len(entries), 3), 255, dtype=np.uint8)])
    palette = Image.new("P", (1, 1))
    palette.putpalette(entries.ravel().tolist())
    return palette


@lru_cache(maxsize=2)
def _rgb_palette_lookup(palette_bytes):
    """Exact nearest palette index for every 24-bit RGB value (16 MiB).

    Pillow's fixed-palette RGB quantizer uses a reduced-color cache which can
    tint a pure-white background. A fixed lookup avoids that artifact and makes
    color assignment independent of pixel/frame traversal order. A small cache
    reuses the table for a second export with the same colors. No dithering.
    """
    from scipy.spatial import cKDTree

    colors = np.frombuffer(palette_bytes, dtype=np.uint8).reshape(256, 3)
    tree = cKDTree(colors.astype(float))
    result = np.empty(1 << 24, dtype=np.uint8)
    for start in range(0, len(result), 1 << 18):
        codes = np.arange(start, min(start + (1 << 18), len(result)), dtype=np.uint32)
        rgb = np.column_stack([codes >> 16, (codes >> 8) & 255, codes & 255])
        result[start : start + len(codes)] = tree.query(rgb, workers=1)[1].astype(np.uint8)
    result.flags.writeable = False
    return result


def _quantize_rgb(rgb, palette_bytes, lookup):
    """One indexed frame from the same immutable RGB lookup in every frame."""
    from PIL import Image

    codes = rgb[:, :, 0].astype(np.uint32) << 16
    codes |= rgb[:, :, 1].astype(np.uint32) << 8
    codes |= rgb[:, :, 2].astype(np.uint32)
    indices = lookup[codes]
    frame = Image.fromarray(indices)
    frame.putpalette(palette_bytes)
    return frame


def _write_gif(filename, plan, delays, hypercube_options, progress=None):
    with closing(_FixedHypercubeCanvas(plan, **hypercube_options)) as canvas:
        with closing(_fixed_palette(canvas.palette_colors)) as palette:
            palette_bytes = bytes(palette.getpalette())
        lookup = _rgb_palette_lookup(palette_bytes)

        def render(position):
            return _quantize_rgb(canvas.draw_sample(int(position)), palette_bytes, lookup)

        _stream_gif(
            filename,
            plan.tour_order,
            delays,
            render,
            "dMHN posterior patient flows; fixed orthographic layout; "
            "Hellinger similarity order, NOT progression time or MCMC order.",
            progress,
        )
        ids, graph = plan.flows.relevant_ids, plan.flows.graph
        return {
            "format": "dMHN-posterior-hypercube-animation",
            "format_version": 1,
            "layout": canvas.layout_report,
            "dpi": hypercube_options["dpi"],
            "pixel_size": canvas.pixel_size,
            "palette_sha256": hashlib.sha256(palette_bytes).hexdigest(),
            "palette": "fixed event colors, antialias-to-white ramps and grayscale; exact RGB nearest-palette lookup; no dithering",
            "max_relative_transition_mass_error": plan.flows.max_conservation_error,
            "observed_genotype_counts": graph.counts.tolist(),
            "edge_sources": graph.source[ids].tolist(),
            "edge_targets": graph.target[ids].tolist(),
            "edge_events": graph.event[ids].tolist(),
            "rendered_zero_width_edge_values": int(np.count_nonzero(plan.flows.selected_flows == 0)),
            "no_pruning_note": "All structurally relevant edges are retained. Very small widths can be below pixel resolution.",
            "interpolation": False,
            "title": None,
            "interpretation": "empirical endpoint-conditioned patient flows for actual posterior draws; "
            "Hellinger similarity order is not biological time, an MCMC trace, or a convergence diagnostic",
        }


def _progress(label, total, enabled):
    """Update a single terminal line, or log the start of each step once."""
    if not enabled:
        return None
    if not sys.stdout.isatty():
        print(f"{label} ({total})...", flush=True)
        return None

    last = -1

    def update(done, total):
        nonlocal last
        percent = 100 * done // total
        if percent != last:
            print(f"\r{label} {done}/{total}", end="\n" if done == total else "", flush=True)
            last = percent

    update(0, total)
    return update


def _flow_metadata(plan):
    ids, order = plan.flows.relevant_ids, plan.tour_order
    return {
        "timing": "equal target dwell times; cumulative rounding to GIF 10 ms clock, independent of model values",
        "source_samples_sha256": plan.flows.source_samples_sha256,
        "data_counts_sha256": plan.data_sha256,
        "selection": "uniform over retained indices without replacement; repeated states retained",
        "source_parameter_order": "row-major (n+1,n) log_theta followed by log_delta0",
        "selected_parameters_sha256": hashlib.sha256(
            plan.selected_parameters[order].astype("<f8", copy=False).tobytes()
        ).hexdigest(),
        "frame_log_flows_sha256": hashlib.sha256(
            plan.flows.selected_log_flows[order].astype("<f8", copy=False).tobytes()
        ).hexdigest(),
        "flow_normalization_total": plan.flows.total_transitions,
        "min_flow": 0.0,
        "cutoff_used": False,
        "displayed_edge_ids": ids.tolist(),
        "edge_draw_order": ids[plan.painter_order].tolist(),
        "edge_mean_scope": "ALL retained posterior draws, including repeated states",
        "edge_mean_draw_count": plan.flows.mean_draw_count,
        "posterior_mean_edge_flows": plan.flows.mean_flows.tolist(),
        "posterior_mean_log_edge_flows": plan.flows.mean_log_flows.tolist(),
    }


def _animate_flows(
    posterior,
    states,
    filename,
    *,
    fps,
    duration,
    random_state,
    layout_seed,
    dpi,
    overwrite,
    vertex_scale,
    edge_scale,
    dot_size,
    label_size,
    vertical_weights,
    event_colors,
    figsize,
    show_progress,
    prepare_plan,
    writer,
):
    """Shared validation, flow calculation and export for all hypercube GIFs."""
    fps, duration, n_frames, delays = _timing(fps, duration)
    dpi = _positive_number(dpi, "dpi")
    if not isinstance(show_progress, (bool, np.bool_)):
        raise ValueError("show_progress must be a boolean.")  # noqa: TRY004
    if random_state is not None:
        random_state = integer(random_state, "random_state")
    layout_seed = validate_layout_seed(layout_seed)
    if figsize is not None:
        if np.shape(figsize) != (2,):
            raise ValueError("figsize must be a width/height pair in inches.")
        figsize = tuple(_positive_number(v, "figsize") for v in figsize)
        if figsize[0] * figsize[1] * dpi**2 > 25_000_000:
            raise ValueError("Animation exceeds 25 million pixels per frame. Reduce dpi or figsize.")
    options = {
        "dpi": dpi,
        "layout_seed": layout_seed,
        "vertical_weights": vertical_weights,
        "event_colors": event_colors,
        "figsize": figsize,
        "vertex_scale": _positive_number(vertex_scale, "vertex_scale"),
        "edge_scale": _positive_number(edge_scale, "edge_scale"),
        "dot_size": _positive_number(dot_size, "dot_size"),
        "label_size": _positive_number(label_size, "label_size"),
    }
    path = _output_path(filename, overwrite)
    samples, events, x = _validated_inputs(posterior, states, n_frames)
    _event_palette(events, event_colors)
    rng = np.random.default_rng(random_state)
    progress = _progress("Computing edge flows", samples.shape[0] * samples.shape[1], show_progress)
    plan = prepare_plan(
        samples, events, x, n_frames, rng, progress=progress, vertical_weights=vertical_weights
    )
    _check_playback(delays)

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{path.stem}-", dir=path.parent) as work:
        gif_file = Path(work) / "animation.gif"
        render = writer(
            gif_file, plan, delays, options, progress=_progress("Rendering frames", n_frames, show_progress)
        )
        report = {
            **render,
            **_frame_metadata(
                path,
                events,
                fps,
                duration,
                delays,
                plan.source_shape,
                random_state,
                plan.selected_indices,
                plan.tour_order,
                plan.tour_report,
            ),
            "layout_seed": layout_seed,
            **_flow_metadata(plan),
        }
        return _save_animation(gif_file, path, report, overwrite)


def animate_hypercube(
    posterior,
    states,
    filename,
    *,
    fps=30,
    duration=10.0,
    random_state=0,
    layout_seed=1729,
    dpi=96,
    overwrite=False,
    vertex_scale=12.0,
    edge_scale=0.12,
    dot_size=6.0,
    label_size=9.0,
    vertical_weights=None,
    event_colors=None,
    figsize=None,
    show_progress=False,
):
    """Animate posterior hypercube flows and return the GIF metadata.

    Supply sequenced rows in posterior event order. Each frame uses one
    retained draw and the same empirical counts. The default selects 300
    indices without replacement for a 10-second loop at 30 fps.

    Frame order minimizes jumps in normalized edge usage using a closed
    approximate tour. With T equal to the observed mutation count,
    H(a,b) = ||sqrt(F_a/T) - sqrt(F_b/T)||_2 / sqrt(2).

    All structurally relevant edges are drawn in increasing order of their
    arithmetic mean flow across all draws. Only widths change across frames,
    in points per expected traversal times edge_scale.

    random_state controls selection and tour starts. layout_seed controls
    the fixed projection search, which vertical_weights can bypass. Other
    rendering options follow the static hypercube plot. The .meta.json file
    records source indices, projection, mean flows, timing and checksums.
    """
    return _animate_flows(
        posterior,
        states,
        filename,
        fps=fps,
        duration=duration,
        random_state=random_state,
        layout_seed=layout_seed,
        dpi=dpi,
        overwrite=overwrite,
        vertex_scale=vertex_scale,
        edge_scale=edge_scale,
        dot_size=dot_size,
        label_size=label_size,
        vertical_weights=vertical_weights,
        event_colors=event_colors,
        figsize=figsize,
        show_progress=show_progress,
        prepare_plan=_prepare_plan,
        writer=_write_gif,
    )


def _flow_cli(argv, animate, description, *, combined=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("posterior", type=Path, help="Saved post-warmup posterior.npz")
    parser.add_argument("data", type=Path, help="Sequenced-patient CSV in posterior mutation order")
    parser.add_argument("--output", type=Path, required=True, help="Output GIF and .meta.json sidecar")
    parser.add_argument("--fps", type=float, default=30)
    parser.add_argument("--duration", type=float, default=10)
    parser.add_argument("--seed", type=int, default=0, help="Frame selection and tour seed")
    parser.add_argument("--layout-seed", type=int, default=1729, help="Hypercube layout seed")
    if combined:
        parser.add_argument("--parameter-dpi", type=float, default=120)
        parser.add_argument("--hypercube-dpi", type=float, default=96)
        parser.add_argument(
            "--matrix-scale",
            type=float,
            default=0.35,
            help="Heatmap height / hypercube axes height (default 0.35)",
        )
        parser.add_argument("--gap-pixels", type=int, default=18, help="White gap between panels")
    else:
        parser.add_argument("--dpi", type=float, default=96)
    parser.add_argument("--vertex-scale", type=float, default=12)
    parser.add_argument("--edge-scale", type=float, default=0.12)
    parser.add_argument("--dot-size", type=float, default=6 if combined else 4)
    parser.add_argument("--label-size", type=float, default=9)
    parser.add_argument(
        "--figsize", type=float, nargs=2, metavar=("WIDTH", "HEIGHT"), help="Fixed hypercube size in inches"
    )
    parser.add_argument("--layout-from", type=Path, help="Reuse projection from a .meta.json file")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    inputs = (args.posterior, args.data, args.layout_from)
    protected = {os.path.realpath(path) for path in inputs if path is not None}
    if any(os.path.realpath(p) in protected for p in (args.output, args.output.with_suffix(".meta.json"))):
        parser.error("Output GIF/metadata must not overwrite an input, including the saved layout.")

    import matplotlib

    matplotlib.use("Agg")
    from .mcmc import Posterior

    try:
        posterior = Posterior.load(args.posterior)
        data = pd.read_csv(args.data)
        weights = None
        if args.layout_from is not None:
            saved = json.loads(args.layout_from.read_text(encoding="utf-8"))
            weights = saved_projection(
                saved.get("hypercube_panel", saved.get("layout", saved)), posterior.events
            )
        if combined:
            options = {
                "parameter_dpi": args.parameter_dpi,
                "hypercube_dpi": args.hypercube_dpi,
                "gap_pixels": args.gap_pixels,
                "matrix_scale": args.matrix_scale,
            }
        else:
            options = {"dpi": args.dpi}
        report = animate(
            posterior,
            data,
            args.output,
            fps=args.fps,
            duration=args.duration,
            random_state=args.seed,
            layout_seed=args.layout_seed,
            vertical_weights=weights,
            vertex_scale=args.vertex_scale,
            edge_scale=args.edge_scale,
            dot_size=args.dot_size,
            label_size=args.label_size,
            figsize=args.figsize,
            overwrite=args.overwrite,
            show_progress=True,
            **options,
        )
    except (ValueError, TypeError, OSError, FloatingPointError) as exc:
        parser.exit(2, f"Animation error: {exc}\n")
    _print_result(report)
    return 0


def main(argv=None):
    return _flow_cli(argv, animate_hypercube, "Animate dMHN posterior hypercube flows.")


if __name__ == "__main__":
    raise SystemExit(main())
