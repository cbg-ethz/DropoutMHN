"""Synchronized posterior parameter and hypercube panels in a single GIF."""

from __future__ import annotations

import hashlib
from contextlib import ExitStack, closing
from functools import partial
from itertools import pairwise

import numpy as np

from ._validation import integer
from .animation import (
    _limits,
    _make_figure,
    _plot_values,
    _positive_number,
    _stream_gif,
)
from .hypercube_animation import (
    _animate_flows,
    _FixedHypercubeCanvas,
    _flow_cli,
    _prepare_plan,
)

__all__ = ["animate_combined"]


def _parameter_layout(fig, base_image, effect_image, height_pixels=None):
    """Reflow this figure only: square cells, no title, two bottom colorbars.

    The existing images, colormaps, norms, tick labels and colorbars are reused.
    Positions are calculated in physical points, including measured text extents,
    then frozen. No raster rescaling or modification of the source plot occurs.
    """
    from matplotlib.transforms import Bbox

    # Remove figure-level titles independently of their text.
    for text in list(fig.texts):
        text.remove()
    fig._suptitle = None
    fig._supxlabel = None
    fig._supylabel = None
    fig.set_layout_engine("none")
    for ax in fig.axes:
        for location in ("left", "center", "right"):
            ax.set_title("", loc=location)

    base_ax, effect_ax = base_image.axes, effect_image.axes
    base_bar, effect_bar = base_image.colorbar, effect_image.colorbar
    if base_bar is None or effect_bar is None:
        raise ValueError("The parameter renderer must supply the base-rate and effect colorbars.")
    bars = (base_bar, effect_bar)
    kept = (base_ax, effect_ax, base_bar.ax, effect_bar.ax)
    # Remove the now-empty colorbar holder.
    for ax in list(fig.axes):
        if ax not in kept:
            fig.delaxes(ax)
    for ax in kept:
        ax.set_axes_locator(None)
        ax.set_box_aspect(None)
    for ax in (base_ax, effect_ax):
        ax.set_aspect("equal", adjustable="box")
        ax.set_anchor("C")
    for bar, label in zip(bars, ("Log base rate", "Log effect")):
        bar.ax.set_aspect("auto")
        bar.ax.xaxis.set_ticks_position("bottom")
        bar.ax.xaxis.set_label_position("bottom")
        bar.set_label(label, fontsize=8, labelpad=4)

    n_rows, n_events = np.asarray(effect_image.get_array()).shape
    height_pt = max(144.0, 24.0 * n_rows) if height_pixels is None else float(height_pixels) * 72.0 / fig.dpi
    if not np.isfinite(height_pt) or height_pt <= 0:
        raise ValueError("The requested matrix height must be finite and positive.")
    # Guard before allocating an enlarged Agg buffer.
    if (height_pt * fig.dpi / 72.0) ** 2 > 25_000_000:
        raise ValueError("Parameter panel is too large. Reduce matrix_scale or hypercube_dpi.")
    cell = height_pt / n_rows
    column_gap = min(14.0, max(6.0, cell * 0.25))
    body_width = cell * (n_events + 1) + column_gap
    origin_x, origin_y = 100.0, 150.0
    rects = {
        base_ax: (origin_x, origin_y, cell, height_pt),
        effect_ax: (origin_x + cell + column_gap, origin_y, n_events * cell, height_pt),
        base_bar.ax: (origin_x, 50.0, 90.0, 8.0),
        effect_bar.ax: (origin_x + 120.0, 50.0, 90.0, 8.0),
    }
    fig.set_size_inches((body_width + 220.0) / 72.0, (height_pt + 240.0) / 72.0, forward=False)

    def position_axes():
        w_pt, h_pt = fig.get_size_inches() * 72.0
        for ax, (x, y, w, h) in rects.items():
            ax.set_position([x / w_pt, y / h_pt, w / w_pt, h / h_pt])

    position_axes()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ppp = renderer.points_to_pixels(1.0)
    heat_tight = Bbox.union([ax.get_tightbbox(renderer) for ax in (base_ax, effect_ax)])
    # Account for rotated event labels above the bars.
    bar_top = heat_tight.y0 / ppp - 12.0
    bar_gap = 20.0
    min_bar_width = 80.0
    for bar in bars:
        label_width = bar.ax.xaxis.label.get_window_extent(renderer).width / ppp
        ticks = [
            t.get_window_extent(renderer).width / ppp for t in bar.ax.get_xticklabels() if t.get_visible()
        ]
        needed_ticks = max((((a + b) / 2 + 8.0) * (len(ticks) - 1) for a, b in pairwise(ticks)), default=0.0)
        min_bar_width = max(min_bar_width, label_width + 8.0, needed_ticks)
    row_width = max(body_width, 2 * min_bar_width + bar_gap)
    bar_width = (row_width - bar_gap) / 2
    row_left = origin_x + (body_width - row_width) / 2
    rects[base_bar.ax] = (row_left, bar_top - 8.0, bar_width, 8.0)
    rects[effect_bar.ax] = (row_left + bar_width + bar_gap, bar_top - 8.0, bar_width, 8.0)
    position_axes()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # Measure the matrix, labels and both bars together for constant padding.
    tight = Bbox.union([ax.get_tightbbox(renderer) for ax in kept])
    ppp = renderer.points_to_pixels(1.0)
    lo = np.array([tight.x0, tight.y0]) / ppp
    hi = np.array([tight.x1, tight.y1]) / ppp
    padding_pt = 8.0
    size_pixels = np.ceil((hi - lo + 2 * padding_pt) * fig.dpi / 72.0).astype(int)
    if np.any(size_pixels < 1) or np.prod(size_pixels, dtype=float) > 25_000_000:
        raise ValueError("Parameter panel exceeds 25 million pixels. Reduce matrix_scale or hypercube_dpi.")
    fig.set_size_inches(size_pixels / fig.dpi, forward=False)
    shift = padding_pt - lo
    rects = {ax: (x + shift[0], y + shift[1], w, h) for ax, (x, y, w, h) in rects.items()}
    position_axes()
    fig.canvas.draw()
    return base_bar, effect_bar


class _FixedParameterCanvas:
    """Native matrix contents with a fixed, title-free bottom-colorbar layout."""

    def __init__(self, vectors, events, *, dpi, height_pixels=None):
        import matplotlib.pyplot as plt

        self.figure = None
        self.events = tuple(events)
        self._limits = _limits(vectors, len(events))
        try:
            self.figure, self.base_image, self.effect_image = _make_figure(
                vectors[0], events, self._limits[0], self._limits[1], dpi
            )
            self.base_bar, self.effect_bar = _parameter_layout(
                self.figure, self.base_image, self.effect_image, height_pixels
            )
            self.pixel_size = list(self.figure.canvas.get_width_height())
            self._geometry = self._geometry_key()
            bbox = self.effect_image.axes.get_window_extent()
            self.matrix_height_pixels = float(bbox.height)
            # RGB row zero is at the top, unlike Matplotlib's display coordinates.
            self.center_y = self.pixel_size[1] - (bbox.y0 + bbox.y1) / 2
            self.report = {
                "pixel_size": self.pixel_size,
                "dpi": dpi,
                "effect_color_limits": list(self._limits[0]),
                "base_color_limits": list(self._limits[1]),
                "title": None,
                "title_present": False,
                "colorbar_layout": "below matrix; log base rate left, log effect right; horizontal",
                "heatmap_height_pixels": self.matrix_height_pixels,
                "heatmap_center_y_pixels_from_top": self.center_y,
                "axes_bounds_pixels_from_bottom": {
                    name: list(ax.get_window_extent().bounds)
                    for name, ax in (
                        ("bases", self.base_image.axes),
                        ("effects", self.effect_image.axes),
                        ("base_colorbar", self.base_bar.ax),
                        ("effect_colorbar", self.effect_bar.ax),
                    )
                },
                "logarithmic": True,
                "cell_annotations": False,
                "interpolation": False,
            }
        except BaseException:
            if self.figure is not None:
                plt.close(self.figure)
            raise

    def _geometry_key(self):
        return (
            tuple(self.figure.canvas.get_width_height()),
            tuple(tuple(ax.get_position().bounds) for ax in self.figure.axes),
        )

    def draw_sample(self, vector):
        b, e = _plot_values(vector, len(self.events))
        self.base_image.set_data(b)
        self.effect_image.set_data(e)
        self.figure.canvas.draw()
        if self._geometry_key() != self._geometry:
            raise RuntimeError("The fixed parameter animation geometry changed during rendering.")
        return np.asarray(self.figure.canvas.buffer_rgba())[:, :, :3]

    def close(self):
        import matplotlib.pyplot as plt

        if self.figure is not None:
            plt.close(self.figure)


def _panel_positions(left_size, right_size, gap, left_center_y=None, right_center_y=None):
    """Align plot centers in top-origin RGB coordinates."""
    lw, lh = map(int, left_size)
    rw, rh = map(int, right_size)
    lc = lh / 2 if left_center_y is None else float(left_center_y)
    rc = rh / 2 if right_center_y is None else float(right_center_y)
    shift = int(np.floor(rc - lc + 0.5))
    left_y, right_y = max(0, shift), max(0, -shift)
    pixel_size = [lw + int(gap) + rw, max(left_y + lh, right_y + rh)]
    if max(pixel_size) > 65535 or np.prod(pixel_size, dtype=float) > 25_000_000:
        raise ValueError(
            "Combined frame exceeds 25 million pixels or the GIF dimensions. "
            "Reduce matrix_scale, hypercube_dpi, or figsize."
        )
    return pixel_size, [0, left_y], [lw + int(gap), right_y]


def _compose_rgb(left, right, gap, *, left_center_y=None, right_center_y=None):
    """White canvas with center-aligned panels, preserving every source pixel."""
    left = np.asarray(left, dtype=np.uint8)
    right = np.asarray(right, dtype=np.uint8)
    if left.ndim != 3 or right.ndim != 3 or left.shape[2] != 3 or right.shape[2] != 3:
        raise ValueError("Panels must be RGB arrays.")
    size, left_xy, right_xy = _panel_positions(
        left.shape[:2][::-1], right.shape[:2][::-1], gap, left_center_y, right_center_y
    )
    canvas = np.full((size[1], size[0], 3), 255, dtype=np.uint8)
    for image, (x, y) in ((left, left_xy), (right, right_xy)):
        canvas[y : y + image.shape[0], x : x + image.shape[1]] = image
    return canvas


def _hypercube_center_y(canvas):
    box = canvas.axes.get_window_extent()
    return canvas.pixel_size[1] - (box.y0 + box.y1) / 2


def _build_palette(render_rgb, order, pixel_size):
    """Use up to six evenly spaced frames to choose one palette for the loop."""
    from PIL import Image

    indices = np.linspace(0, len(order) - 1, num=min(6, len(order)), dtype=int)
    width, height = pixel_size
    mosaic = np.empty((height * len(indices), width, 3), dtype=np.uint8)
    for row, idx in enumerate(indices):
        mosaic[row * height : (row + 1) * height] = render_rgb(order[idx])
    with Image.fromarray(mosaic) as image:
        palette = image.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    return palette, indices.tolist()


def _write_gif(
    filename,
    plan,
    delays,
    hypercube_options,
    *,
    parameter_dpi,
    gap_pixels,
    matrix_scale,
    by_parameters,
    progress=None,
):
    from PIL import Image

    with ExitStack() as stack:
        # Resolve automatic hypercube enlargement before sizing the matrix.
        cube = stack.enter_context(closing(_FixedHypercubeCanvas(plan, **hypercube_options)))
        height = cube.axes.get_window_extent().height
        matrix = stack.enter_context(
            closing(
                _FixedParameterCanvas(
                    plan.selected_parameters[plan.tour_order],
                    plan.flows.graph.events,
                    dpi=parameter_dpi,
                    height_pixels=matrix_scale * height,
                )
            )
        )
        right_center = _hypercube_center_y(cube)
        pixel_size, left_xy, right_xy = _panel_positions(
            matrix.pixel_size, cube.pixel_size, gap_pixels, matrix.center_y, right_center
        )

        def render_rgb(position):
            position = int(position)
            left = matrix.draw_sample(plan.selected_parameters[position])
            right = cube.draw_sample(position)
            rgb = _compose_rgb(
                left, right, gap_pixels, left_center_y=matrix.center_y, right_center_y=right_center
            )
            if list(rgb.shape[:2][::-1]) != pixel_size:
                raise RuntimeError("Combined animation geometry changed during rendering.")
            return rgb

        palette, palette_positions = _build_palette(render_rgb, plan.tour_order, pixel_size)
        stack.callback(palette.close)
        palette_hash = hashlib.sha256(bytes(palette.getpalette())).hexdigest()

        def render(position):
            with Image.fromarray(render_rgb(position)) as rgb:
                return rgb.quantize(palette=palette, dither=Image.Dither.NONE)

        if by_parameters:
            output_format = "dMHN-posterior-combined-animation-parameters"
            order_source = "parameter Euclidean tour; hypercube panel follows the same draw order exactly"
            criterion = "Euclidean-parameter"
            comment = "parameter Euclidean"
        else:
            output_format = "dMHN-posterior-combined-animation"
            order_source = "hypercube Hellinger tour; parameter panel follows the same draw order exactly"
            criterion = "Hellinger"
            comment = "hypercube Hellinger"

        _stream_gif(
            filename,
            plan.tour_order,
            delays,
            render,
            "dMHN posterior draws: parameter matrix plus hypercube; "
            f"{comment} similarity order, not time or MCMC order.",
            progress,
        )
        return {
            "format": output_format,
            "format_version": 1 if by_parameters else 2,
            "frame_order_source": order_source,
            "parameter_dpi": parameter_dpi,
            "hypercube_dpi": hypercube_options["dpi"],
            "parameter_panel_pixel_size": matrix.pixel_size,
            "hypercube_panel_pixel_size": cube.pixel_size,
            "gap_pixels": int(gap_pixels),
            "matrix_scale": matrix_scale,
            "matrix_scale_definition": "heatmap body height / hypercube axes height; excludes labels and colorbars",
            "actual_matrix_scale": matrix.matrix_height_pixels / height,
            "vertical_alignment": "heatmap body center aligned to hypercube axes center",
            "parameter_panel_offset_pixels": left_xy,
            "hypercube_panel_offset_pixels": right_xy,
            "vertical_alignment_error_pixels": left_xy[1] + matrix.center_y - right_xy[1] - right_center,
            "palette_frame_positions": palette_positions,
            "palette_sha256": palette_hash,
            "pixel_size": pixel_size,
            "parameter_panel": matrix.report,
            "hypercube_panel": cube.layout_report,
            "palette": "fixed 256-color palette derived from representative combined frames; no dithering",
            "interpretation": "parameter matrix plus empirical endpoint-conditioned patient flows for actual posterior draws; "
            f"the {criterion} similarity order is not biological time, an MCMC trace, or a convergence diagnostic",
        }


def _animate_combined(
    posterior,
    states,
    filename,
    *,
    by_parameters,
    parameter_dpi,
    hypercube_dpi,
    matrix_scale,
    gap_pixels,
    **options,
):
    writer = partial(
        _write_gif,
        by_parameters=by_parameters,
        parameter_dpi=_positive_number(parameter_dpi, "parameter_dpi"),
        matrix_scale=_positive_number(matrix_scale, "matrix_scale"),
        gap_pixels=integer(gap_pixels, "gap_pixels"),
    )
    return _animate_flows(
        posterior,
        states,
        filename,
        dpi=_positive_number(hypercube_dpi, "hypercube_dpi"),
        prepare_plan=partial(_prepare_plan, by_parameters=by_parameters),
        writer=writer,
        **options,
    )


def animate_combined(
    posterior,
    states,
    filename,
    *,
    fps=30,
    duration=10.0,
    random_state=0,
    layout_seed=1729,
    parameter_dpi=120,
    hypercube_dpi=96,
    overwrite=False,
    gap_pixels=18,
    vertex_scale=12.0,
    edge_scale=0.12,
    dot_size=6.0,
    label_size=9.0,
    vertical_weights=None,
    event_colors=None,
    figsize=None,
    show_progress=False,
    matrix_scale=0.35,
):
    """Animate posterior matrices and hypercube flows side by side.

    The Hellinger tour of the hypercube flows sets frame order. Both panels
    show the same draw. The matrix has horizontal colorbars underneath and
    its body is vertically centered on the hypercube axes.

    matrix_scale gives the heatmap height relative to the final hypercube
    axes height. parameter_dpi controls matrix text resolution and
    hypercube_dpi controls the right panel resolution.
    """
    return _animate_combined(
        posterior,
        states,
        filename,
        by_parameters=False,
        fps=fps,
        duration=duration,
        random_state=random_state,
        layout_seed=layout_seed,
        parameter_dpi=parameter_dpi,
        hypercube_dpi=hypercube_dpi,
        overwrite=overwrite,
        gap_pixels=gap_pixels,
        vertex_scale=vertex_scale,
        edge_scale=edge_scale,
        dot_size=dot_size,
        label_size=label_size,
        vertical_weights=vertical_weights,
        event_colors=event_colors,
        figsize=figsize,
        show_progress=show_progress,
        matrix_scale=matrix_scale,
    )


def main(argv=None):
    return _flow_cli(
        argv, animate_combined, "Animate matrices and hypercube flows in flow order.", combined=True
    )


if __name__ == "__main__":
    raise SystemExit(main())
