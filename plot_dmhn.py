#!/usr/bin/env python3
"""Plot a saved dMHN model, posterior intervals or hypercube without refitting."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="kind", required=True)
    for name, description in (
        ("matrix", "Plot the fitted parameter matrix"),
        ("intervals", "Plot posterior credible intervals"),
        ("hypercube", "Plot fitted patient flows using an animation layout"),
    ):
        c = commands.add_parser(name, help=description)
        c.add_argument("model", type=Path, help="Saved dMHN model")
        c.add_argument("--output", type=Path, required=True, help="Output PNG or SVG")
        c.add_argument("--dpi", type=float, help="PNG resolution")
        c.add_argument("--overwrite", action="store_true", help="Replace an existing plot")
        if name == "matrix":
            c.add_argument("--log-values", action="store_true", help="Use the log scale")
        elif name == "intervals":
            c.add_argument("posterior", type=Path, help="Saved posterior.npz")
            c.add_argument("--interval", type=float, default=0.90, help="Interval mass (default 0.90)")
            # Older commands may pass this flag. Interval colors always use log quantiles.
            c.add_argument("--log-values", action="store_true", help=argparse.SUPPRESS)
        else:
            c.add_argument("data", type=Path, help="CSV used for the animation")
            c.add_argument("--layout-from", type=Path, required=True, help="Animation .meta.json")
            c.add_argument("--dot-size", type=float, help="Intermediate marker area in points squared")
    return p


def _matrix(model, logarithmic):
    import numpy as np

    base, effects, *_ = model.plot(annot=True, logarithmic=logarithmic)
    # Omit effects that round to one at the displayed precision, keeping base rates.
    neutral = np.around(np.exp(model.log_theta), decimals=2) == 1.0
    for text in list(effects.axes.texts):
        col, row = text.get_position()
        if neutral[row, col]:
            text.remove()
    return base.axes.figure


def _intervals(model, posterior, interval):
    if model.events != posterior.events:
        raise ValueError("Model and posterior mutation names/order differ.")
    fig, _ = posterior.plot_parameter_intervals(
        interval=interval, subdivisions=101, effect_label="Log effect", show_title=False
    )
    return fig


def _hypercube(model, data_file, layout_file, dpi, dot_size):
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    from mhn._hypercube_layout import saved_projection

    saved = json.loads(Path(layout_file).read_text(encoding="utf-8"))
    layout = saved.get("hypercube_panel", saved.get("layout", saved))
    weights = saved_projection(layout, model.events)
    required = (
        "figure_size_inches",
        "axes_position",
        "xlim",
        "ylim",
        "event_colors",
        "edge_draw_order",
        "edge_scale_points_per_expected_patient",
    )
    if not all(key in layout for key in required):
        raise ValueError("Use the .meta.json file from a hypercube animation.")

    data = pd.read_csv(data_file) if isinstance(data_file, (str, Path)) else data_file
    graph = model.hypercube_flows(data)
    expected_hash = saved.get("data_counts_sha256")
    actual_hash = hashlib.sha256(graph.counts.astype("<i8").tobytes()).hexdigest()
    if (expected_hash is not None and expected_hash != actual_hash) or (
        "observed_genotype_counts" in saved and not np.array_equal(graph.counts, saved["observed_genotype_counts"])
    ):
        raise ValueError("Use the same patient data as the animation.")

    # Match the animation geometry and drawing order while using the MAP edge widths.
    native_dpi = float(saved.get("hypercube_dpi", saved.get("dpi", 96)))
    fig, ax = plt.subplots(figsize=layout["figure_size_inches"], dpi=native_dpi, layout="constrained")
    try:
        graph.plot(
            min_flow=0,
            vertical_weights=weights,
            event_colors=layout["event_colors"],
            vertex_scale=layout.get("circle_diameter_points", 12),
            edge_scale=layout["edge_scale_points_per_expected_patient"],
            label_size=layout.get("count_font_size_points", 9),
            dot_size=layout.get("dot_size", 6) if dot_size is None else dot_size,
            draw_order=layout["edge_draw_order"],
            ax=ax,
        )
        fig.set_layout_engine("none")
        ax.set_position(layout["axes_position"])
        ax.set_xlim(layout["xlim"])
        ax.set_ylim(layout["ylim"])
        ax.set_autoscale_on(False)
        if "coordinates" in layout and not np.allclose(
            ax.mhn_hypercube.coordinates, layout["coordinates"], rtol=0, atol=1e-10
        ):
            raise ValueError("The hypercube coordinates differ from the animation.")
    except Exception:
        plt.close(fig)
        raise
    return fig, native_dpi if dpi is None else dpi


def save_plot(
    kind,
    model,
    output,
    *,
    posterior=None,
    data=None,
    layout_from=None,
    dpi=None,
    interval=0.90,
    log_values=False,
    dot_size=None,
    overwrite=False,
):
    """Save one static plot from the fitted model and optional in-memory posterior."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    output = Path(output)
    if output.suffix.lower() not in (".png", ".svg"):
        raise ValueError("Output must end in .png or .svg.")
    if output.exists() and not overwrite:
        raise FileExistsError(f"{output} already exists. Use --overwrite to replace it.")
    if dpi is not None and (not math.isfinite(dpi) or dpi <= 0):
        raise ValueError("DPI must be positive and finite.")
    if kind == "matrix":
        fig = _matrix(model, log_values)
    elif kind == "intervals":
        if posterior is None:
            raise ValueError("Interval plots require a posterior.")
        fig = _intervals(model, posterior, interval)
    elif kind == "hypercube":
        if data is None or layout_from is None:
            raise ValueError("Hypercube plots require data and an animation layout.")
        fig, dpi = _hypercube(model, data, layout_from, dpi, dot_size)
    else:
        raise ValueError(f"Unknown plot type {kind!r}.")
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        with mpl.rc_context({"svg.fonttype": "none", "savefig.bbox": None}):
            fig.savefig(output, dpi=dpi or 300, bbox_inches=None if kind == "hypercube" else "tight")
    finally:
        plt.close(fig)


def main(argv=None) -> int:
    p = parser()
    args = p.parse_args(argv)
    try:
        import matplotlib

        matplotlib.use("Agg")
        from mhn.dmhn import Posterior, dMHN
    except ImportError as exc:
        p.exit(2, f"Import failed ({exc}). Check the installation.\n")
    try:
        options = vars(args).copy()
        output = options.pop("output")
        kind = options.pop("kind")
        if any(path.resolve() == output.resolve() for path in options.values() if isinstance(path, Path)):
            raise ValueError("Output would overwrite an input file.")
        model = dMHN.load(options.pop("model"))
        if kind == "intervals":
            options["posterior"] = Posterior.load(options["posterior"])
        save_plot(kind, model, output, **options)
    except (ValueError, TypeError, OSError, KeyError, FloatingPointError) as exc:
        p.exit(2, f"Plot error: {exc}\n")
    print(f"Saved {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
