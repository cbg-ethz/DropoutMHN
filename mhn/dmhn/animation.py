"""Render posterior draws as a GIF and record the source index for every frame.

A closed similarity tour determines display order. Assess convergence on the
original chains, since adjacent frames need not be consecutive MCMC draws.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import tempfile
import warnings
from contextlib import closing
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist, squareform

from ._validation import MAX_EVENTS, integer, names

# Pairwise tour distances require quadratic memory.
_MAX_FRAMES = 2000
_TOUR_STARTS = 8


def _positive_number(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite positive number.")  # noqa: TRY004
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite positive number.") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a finite positive number.")
    return number


def _timing(fps, duration):
    """Round cumulative timestamps to keep the total duration within 5 ms."""
    fps = _positive_number(fps, "fps")
    duration = _positive_number(duration, "duration")
    if fps > 100:
        raise ValueError("GIF has 10 ms timing resolution; fps must be <= 100.")
    count = fps * duration
    if not math.isfinite(count) or count > _MAX_FRAMES + 0.49:
        raise ValueError(
            f"At most {_MAX_FRAMES} frames are supported by the quadratic TSP solver. Reduce fps or duration."
        )
    frames = math.floor(count + 0.5)
    if frames < 2:
        raise ValueError("fps * duration must round to at least two frames.")
    ticks = duration * 100
    if not math.isfinite(ticks) or ticks > 65535 * frames:
        raise ValueError("Requested duration exceeds GIF's maximum delay per frame.")
    total_ticks = math.floor(ticks + 0.5)
    boundaries = np.floor(np.arange(frames + 1) * (total_ticks / frames) + 0.5).astype(np.int64)
    delays = np.diff(boundaries) * 10
    if np.any(delays < 10) or np.any(delays > 655350):
        raise ValueError("Requested timing cannot be represented by GIF frame delays.")
    return fps, duration, frames, delays


def _cycle_length(order, distances):
    return float(np.sum(distances[order, np.roll(order, -1)]))


def _nearest_neighbor(distances, start):
    size = len(distances)
    order = np.empty(size, dtype=np.int64)
    remaining = np.ones(size, dtype=bool)
    order[0] = start
    remaining[start] = False
    for k in range(1, size):
        row = np.where(remaining, distances[order[k - 1]], np.inf)
        order[k] = np.argmin(row)
        remaining[order[k]] = False
    return order


def _two_opt(order, distances):
    """Best-improvement 2-opt, including the edge back to the first frame."""
    order = np.array(order, dtype=np.int64, copy=True)
    size = len(order)
    if size < 4:
        return order
    i, j = np.triu_indices(size, k=2)
    keep = ~((i == 0) & (j == size - 1))  # Adjacent edges across the seam.
    i, j = i[keep], j[keep]
    tolerance = 1e-12 * max(1.0, _cycle_length(order, distances) / size)
    # Limit work on large tours.
    for _ in range(1000):
        a, b = order[i], order[i + 1]
        c, d = order[j], order[(j + 1) % size]
        changes = distances[a, c] + distances[b, d] - distances[a, b] - distances[c, d]
        best = int(np.argmin(changes))
        if changes[best] >= -tolerance:
            break
        lo, hi = int(i[best] + 1), int(j[best] + 1)
        order[lo:hi] = order[lo:hi][::-1]
    return order


def _tour_starts(count, rng):
    extra = rng.choice(np.arange(1, count), min(_TOUR_STARTS - 1, count - 1), replace=False)
    return np.r_[0, extra]


def _tour(vectors, rng):
    """Find a short closed tour using Euclidean distances in the given coordinates."""
    distances = squareform(pdist(vectors, metric="euclidean"))
    if not np.all(np.isfinite(distances)):
        raise ValueError("Log-parameter magnitudes overflowed the Euclidean distances.")
    count = len(vectors)
    # Include the original random order as a fallback: never return a worse tour.
    original = np.arange(count)
    best = _two_opt(original, distances)
    best_length = _cycle_length(best, distances)
    starts = _tour_starts(count, rng)
    for start in starts:
        candidate = _two_opt(_nearest_neighbor(distances, int(start)), distances)
        length = _cycle_length(candidate, distances)
        if length < best_length:
            best, best_length = candidate, length
    # Fix rotation/orientation without choosing a special model to display longer.
    best = np.roll(best, -int(np.flatnonzero(best == 0)[0]))
    if best[-1] < best[1]:
        best = np.r_[best[:1], best[:0:-1]]
    edges = distances[best, np.roll(best, -1)]
    return best, {
        "algorithm": "multi-start nearest-neighbor plus closed-tour 2-opt (approximate)",
        "nearest_neighbor_starts": len(starts),
        "distance": "unstandardized Euclidean distance in all packed natural-log parameters",
        "original_cycle_length": _cycle_length(original, distances),
        "tour_cycle_length": float(edges.sum()),
        "largest_jump": float(edges.max()),
        "closing_jump": float(edges[-1]),
        "edge_lengths": edges.tolist(),
    }


def _plot_values(vector, n):
    matrix = vector[:-1].reshape(n + 1, n)
    bases = np.r_[np.diag(matrix[:n]), vector[-1]][:, None]
    effects = matrix.copy()
    np.fill_diagonal(effects, 0.0)  # Base rates appear only in the base column.
    return bases, effects


def _limits(vectors, n):
    matrices = vectors[:, :-1].reshape(-1, n + 1, n)
    mask = np.ones((n + 1, n), dtype=bool)
    np.fill_diagonal(mask, False)
    extreme = max(0.1, float(np.max(np.abs(matrices[:, mask]))))
    bases = np.c_[np.diagonal(matrices[:, :n], axis1=1, axis2=2), vectors[:, -1]]
    lo, hi = float(bases.min()), float(bases.max())
    if lo == hi:
        lo, hi = lo - 0.5, hi + 0.5
    return (-extreme, extreme), (lo, hi)


def _make_figure(vector, events, limits, base_limits, dpi):
    """Build a fixed heatmap with shared color limits for all draws."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import Normalize
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    from .model import dMHN

    n = len(events)
    model = dMHN(vector[:-1].reshape(n + 1, n), vector[-1], events)
    with plt.ioff():
        images = model.plot(annot=False, logarithmic=True, overlay_restriction_mask=False)
    base_image, effect_image, effect_bar, base_bar = images
    fig = base_image.axes.figure
    try:
        # An Agg canvas local to this figure works in headless and GUI sessions.
        FigureCanvasAgg(fig)
        fig.set_dpi(dpi)
        fig.set_size_inches(max(6.5, fig.get_figwidth()), max(4.5, fig.get_figheight() + 0.4))
        fig.suptitle("posterior samples of MHN parameters", fontsize=10)
        for image, bar, bounds, label in (
            (base_image, base_bar, base_limits, "Log base rate"),
            (effect_image, effect_bar, limits, "Log effect"),
        ):
            image.set_norm(Normalize(*bounds))
            image.set_interpolation("nearest")
            bar.locator = FixedLocator([bounds[0], 0.0, bounds[1]] if image is effect_image else list(bounds))
            bar.formatter = FuncFormatter(lambda value, position: f"{value:.2g}")
            bar.update_ticks()
            bar.ax.xaxis.set_minor_locator(NullLocator())
            bar.ax.set_title(label, fontsize=8, pad=5)
        fig.canvas.draw()
        # Layout must not move when data change from one draw to the next.
        fig.set_layout_engine(None)
        # Give both bars a fixed, readable position in the native right panel.
        right = fig.axes[2].get_position()
        heatmap = effect_image.axes.get_position()
        for bar, fraction in ((base_bar, 0.23), (effect_bar, 0.63)):
            bar.ax.set_axes_locator(None)
            bar.ax.set_box_aspect(None)
            bar.ax.set_position(
                [right.x0, heatmap.y0 + fraction * heatmap.height, max(0.10, 0.94 - right.x0), 0.027]
            )
        fig.canvas.draw()
        return fig, base_image, effect_image
    except BaseException:
        plt.close(fig)
        raise


def _palette(base_image, effect_image):
    """One fixed palette for every frame; no per-frame quantization or dithering."""
    from PIL import Image

    effects = effect_image.cmap(np.linspace(0, 1, 129))[:, :3]
    bases = base_image.cmap(np.linspace(0, 1, 95))[:, :3]
    gray = np.repeat(np.linspace(0, 1, 32)[:, None], 3, axis=1)
    rgb = np.rint(np.vstack((effects, bases, gray)) * 255).astype(np.uint8)
    palette = Image.new("P", (1, 1))
    palette.putpalette(rgb.ravel().tolist())
    return palette


def _stream_gif(filename, positions, delays, render, comment, progress=None):
    """Encode all frames with a single palette, even when consecutive draws repeat.

    Pillow's multi-frame save can merge identical frames. Writing individual
    image blocks preserves the draw indices and keeps one rendered frame in memory.
    """
    from PIL import GifImagePlugin

    with open(filename, "wb") as handle:
        for number, (position, delay) in enumerate(zip(positions, delays, strict=True), start=1):
            with closing(render(position)) as frame:
                if number == 1:
                    info = {"loop": 0, "optimize": False, "comment": comment}
                    header, _ = GifImagePlugin.getheader(frame, info=info)
                    handle.writelines(header)
                handle.writelines(
                    GifImagePlugin.getdata(
                        frame, duration=int(delay), disposal=1, include_color_table=False, optimize=False
                    )
                )
            if progress is not None:
                progress(number, len(delays))
        handle.write(b";")  # GIF trailer


def _write_gif(filename, vectors, events, delays, effect_limits, base_limits, dpi):
    import matplotlib.pyplot as plt
    from PIL import Image

    fig, bases, effects = _make_figure(vectors[0], events, effect_limits, base_limits, dpi)
    try:
        with closing(_palette(bases, effects)) as palette:

            def render(vector):
                b, e = _plot_values(vector, len(events))
                bases.set_data(b)
                effects.set_data(e)
                fig.canvas.draw()
                rgba = np.asarray(fig.canvas.buffer_rgba())
                with Image.fromarray(rgba[:, :, :3]) as rgb:
                    return rgb.quantize(palette=palette, dither=Image.Dither.NONE)

            _stream_gif(
                filename,
                vectors,
                delays,
                render,
                "dMHN actual posterior draws; similarity order, not time or MCMC order.",
            )
        return list(fig.canvas.get_width_height())
    finally:
        plt.close(fig)


def _output_path(filename, overwrite):
    if not isinstance(overwrite, (bool, np.bool_)):
        raise ValueError("overwrite must be a boolean.")  # noqa: TRY004
    path = Path(filename).expanduser()
    if path.suffix.lower() != ".gif":
        raise ValueError("Only GIF output is supported; filename must end in .gif.")
    for destination in (path, path.with_suffix(".meta.json")):
        if destination.exists() and not overwrite:
            raise FileExistsError(f"{destination} already exists. Use a new name or overwrite=True.")
        if destination.is_dir():
            raise ValueError(f"Output path is a directory: {destination}")
    return path


def _validated_samples(posterior, n_frames):
    samples = np.asarray(posterior.samples)
    if samples.ndim != 3 or samples.dtype.kind not in "fiu":
        raise ValueError("Posterior samples must be a numeric (chain, retained_draw, parameter) array.")
    events = names(posterior.events, len(posterior.events))
    n = len(events)
    if not 1 <= n <= MAX_EVENTS or samples.shape[-1] != n * (n + 1) + 1:
        raise ValueError("Posterior parameters must contain (n+1,n) log_theta and log_delta0.")
    if not np.isfinite(samples).all():
        raise ValueError("Posterior samples contain nonfinite log parameters.")
    available = samples.shape[0] * samples.shape[1]
    if available < n_frames:
        raise ValueError(
            f"Requested {n_frames} frames but only {available} retained draws are available. "
            "Reduce fps or duration, or extend the chains."
        )
    return samples, events


def _select_draws(samples, n_frames, rng):
    flat = samples.reshape(-1, samples.shape[-1])
    selected = rng.choice(len(flat), size=n_frames, replace=False)
    return selected, np.asarray(flat[selected], dtype=float)


def _check_playback(delays):
    if np.any(delays < 20):
        warnings.warn("Some GIF viewers slow playback above 50 fps.", UserWarning, stacklevel=3)


def _frame_metadata(path, events, fps, duration, delays, shape, seed, selected, order, tour):
    """Map display positions back to the original chains and retained draws."""
    indices = selected[order]
    n_draws = shape[1]
    return {
        "gif": str(path),
        "metadata_file": str(path.with_suffix(".meta.json")),
        "events": events,
        "n_frames": len(delays),
        "requested_fps": fps,
        "requested_duration_seconds": duration,
        "encoded_duration_seconds": float(delays.sum()) / 1000,
        "encoded_mean_fps": float(len(delays) * 1000 / delays.sum()),
        "loop": 0,
        "frame_delays_ms": delays.tolist(),
        "source_shape": list(shape),
        "random_state": seed,
        "selected_flat_indices": selected.tolist(),
        "tour_order": order.tolist(),
        "frame_flat_indices": indices.tolist(),
        "frame_chain_indices": (indices // n_draws).tolist(),
        "frame_draw_indices": (indices % n_draws).tolist(),
        "index_base": 0,
        "tour": tour,
    }


def _hash_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _commit_outputs(pairs, overwrite, work):
    """Commit only complete files; restore existing files if the second write fails."""
    backups, written = {}, []
    for _, target in pairs:
        if target.exists() and not overwrite:
            raise FileExistsError(f"{target} appeared during rendering; output was not replaced.")
        if target.exists():
            backup = work / (str(len(backups)) + ".previous")
            shutil.copy2(target, backup)
            backups[target] = backup
    try:
        for source, target in pairs:
            os.replace(source, target)
            written.append(target)
    except BaseException:
        for target in reversed(written):
            if target in backups:
                os.replace(backups[target], target)
            else:
                target.unlink(missing_ok=True)
        raise


def _save_animation(gif_file, path, report, overwrite):
    """Write the GIF and its sidecar together, after rendering succeeds."""
    import matplotlib
    import PIL
    import scipy

    report["gif_sha256"] = _hash_file(gif_file)
    report["versions"] = {
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "pillow": PIL.__version__,
    }
    metadata_file = gif_file.with_suffix(".meta.json")
    metadata_file.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _commit_outputs(
        [(gif_file, path), (metadata_file, path.with_suffix(".meta.json"))], overwrite, gif_file.parent
    )
    return report


def animate_parameters(
    posterior, filename, *, fps=30, duration=10.0, random_state=0, dpi=120, overwrite=False
):
    """Save a looping GIF of posterior draws and return its metadata.

    Every frame uses the full log-parameter vector of one post-warmup draw,
    including the dropout base. The approximate closed tour uses unscaled
    Euclidean distances. Color limits stay fixed across the selected draws.

    The number of frames is fps times duration in seconds, rounded half up,
    limited to 2..2000 and to the number of available draws. The default
    encodes 300 frames over 10 seconds, with 30 and 40 ms frame delays.
    The seed controls selection without replacement and tour starts.

    The sibling .meta.json file records zero-based draw indices, timing,
    scales and checksums. Set overwrite=True to replace both outputs.
    """
    fps, duration, n_frames, delays = _timing(fps, duration)
    dpi = _positive_number(dpi, "dpi")
    if random_state is not None:
        random_state = integer(random_state, "random_state")
    path = _output_path(filename, overwrite)
    samples, events = _validated_samples(posterior, n_frames)
    rng = np.random.default_rng(random_state)
    selected, vectors = _select_draws(samples, n_frames, rng)
    order, tour_report = _tour(vectors, rng)
    ordered = vectors[order]
    effect_limits, base_limits = _limits(vectors, len(events))
    _check_playback(delays)

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{path.stem}-", dir=path.parent) as work:
        temporary_gif = Path(work) / "animation.gif"
        pixel_size = _write_gif(temporary_gif, ordered, events, delays, effect_limits, base_limits, dpi)
        report = {
            "format": "dMHN-posterior-animation",
            "format_version": 1,
            **_frame_metadata(
                path, events, fps, duration, delays, samples.shape, random_state, selected, order, tour_report
            ),
            "timing": "equal target dwell times, cumulative rounding to GIF's 10 ms clock; independent of parameters",
            "selection": "uniform over retained draw indices without replacement; repeated states retained",
            "distance_parameter_order": "row-major (n+1,n) log_theta, followed by log_delta0, each coordinate once",
            "effect_color_limits": list(effect_limits),
            "base_color_limits": list(base_limits),
            "palette": "fixed: 129 RdBu_r colors, 95 Greens colors, 32 grayscale colors; no dithering",
            "logarithmic": True,
            "cell_annotations": False,
            "interpolation": False,
            "dpi": dpi,
            "pixel_size": pixel_size,
            "selected_vectors_sha256": hashlib.sha256(ordered.astype("<f8").tobytes()).hexdigest(),
            "interpretation": "actual posterior draws in a similarity-ordered loop, not time, an MCMC trace, or a convergence check",
        }
        return _save_animation(temporary_gif, path, report, overwrite)


def _print_result(report):
    print(
        f"Saved {report['n_frames']} frames, {report['encoded_duration_seconds']:g} s per loop: {report['gif']}"
    )


def main(argv=None):
    """Export an existing posterior; intentionally separate from the fitting CLI."""
    parser = argparse.ArgumentParser(
        description="Animate saved dMHN posterior draws as a closed similarity-ordered GIF."
    )
    parser.add_argument("posterior", type=Path, help="Saved posterior.npz; warmup must already be removed")
    parser.add_argument("--output", required=True, type=Path, help="Output .gif (and .meta.json sidecar)")
    parser.add_argument("--fps", type=float, default=30, help="Requested mean frame rate (default: 30)")
    parser.add_argument("--duration", type=float, default=10, help="Seconds per loop (default: 10)")
    parser.add_argument("--seed", type=int, default=0, help="Selection and tour seed (default: 0)")
    parser.add_argument("--dpi", type=float, default=120, help="Heatmap raster resolution (default: 120)")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing animation outputs")
    args = parser.parse_args(argv)
    from .mcmc import Posterior

    try:
        posterior = Posterior.load(args.posterior)
        print("Rendering frames...", flush=True)
        report = animate_parameters(
            posterior,
            args.output,
            fps=args.fps,
            duration=args.duration,
            random_state=args.seed,
            dpi=args.dpi,
            overwrite=args.overwrite,
        )
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Animation error: {exc}\n")
    _print_result(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
