"""Display-only invariants, exact draw provenance, closed tours and GIF encoding."""

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image, ImageSequence
from scipy.spatial.distance import pdist, squareform

from mhn.dmhn import Posterior
from mhn.dmhn import animation as a


def posterior(chains=2, draws=20, n=2):
    return Posterior(
        np.random.default_rng(6).normal(size=(chains, draws, n * (n + 1) + 1)),
        np.zeros((chains, draws)),
        [f"M{i}" for i in range(n)],
        {"keep": [1, 2]},
    )


@pytest.mark.parametrize(
    "fps,duration,count,total_ms",
    [
        (30, 10, 300, 10000),
        (10, 1, 10, 1000),
        (24, 2.5, 60, 2500),
        (29.97, 10, 300, 10000),
        (5, 2.01, 10, 2010),
        (4, 0.625, 3, 630),
    ],
)
def test_timing(fps, duration, count, total_ms):
    _, _, n, delays = a._timing(fps, duration)
    assert n == count and delays.sum() == total_ms
    assert np.all(delays % 10 == 0)
    assert np.ptp(delays) <= 10
    boundaries = np.r_[0, np.cumsum(delays)]
    assert np.max(np.abs(boundaries - np.linspace(0, total_ms, count + 1))) <= 5.0000001


def test_default_timing_does_not_accumulate_truncation_error():
    _, _, n, delays = a._timing(30, 10)
    assert n == 300
    assert np.count_nonzero(delays == 30) == 200
    assert np.count_nonzero(delays == 40) == 100
    assert delays.sum() == 10000


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fps": 0},
        {"fps": -1},
        {"fps": True},
        {"fps": np.nan},
        {"fps": np.inf},
        {"fps": 101},
        {"duration": 0},
        {"duration": -1},
        {"duration": False},
        {"duration": np.inf},
        {"duration": "bad"},
        {"fps": 1, "duration": 0.4},
        {"fps": 100, "duration": 100},
        {"fps": 1e-5, "duration": 2e5},
    ],
)
def test_invalid_timing(kwargs):
    with pytest.raises(ValueError):
        a._timing(**({"fps": 30, "duration": 10} | kwargs))


def test_closed_tour_square():
    v = np.array([[0, 0], [1, 1], [1, 0], [0, 1]], dtype=float)
    before = v.copy()
    order, stats = a._tour(v, np.random.default_rng(0))
    assert set(order) == set(range(4)) and len(order) == 4
    assert stats["tour_cycle_length"] == pytest.approx(4.0)
    assert stats["original_cycle_length"] > stats["tour_cycle_length"]
    assert stats["closing_jump"] == pytest.approx(1.0)
    assert stats["tour_cycle_length"] == pytest.approx(sum(stats["edge_lengths"]))
    np.testing.assert_array_equal(v, before)


@pytest.mark.parametrize("coordinate", range(7))
def test_every_log_coordinate_is_in_the_metric_once(coordinate):
    v = np.zeros((3, 7))
    v[:, coordinate] = [0, 1, 3]
    _, stats = a._tour(v, np.random.default_rng(1))
    # Includes BOTH mutation diagonals and the final dropout-base coordinate.
    assert stats["tour_cycle_length"] == pytest.approx(6.0)


def test_two_opt_correctly_handles_wraparound_edge():
    v = np.random.default_rng(3).normal(size=(12, 5))
    d = squareform(pdist(v))
    initial = np.random.default_rng(5).permutation(12)
    before = initial.copy()
    result = a._two_opt(initial, d)
    assert a._cycle_length(result, d) <= a._cycle_length(initial, d)
    assert set(result) == set(initial)
    # The returned route is 2-opt local optimal, including moves touching closure.
    for i in range(10):
        for j in range(i + 2, 12):
            alternative = result.copy()
            alternative[i + 1 : j + 1] = alternative[i + 1 : j + 1][::-1]
            assert a._cycle_length(alternative, d) >= a._cycle_length(result, d) - 1e-10
    np.testing.assert_array_equal(initial, before)


def test_selection_preserves_draws_and_all_input_state(tmp_path, monkeypatch):
    p = posterior()
    old = copy.deepcopy(p)
    np.random.seed(102)
    old_rng = copy.deepcopy(np.random.get_state())
    captured = []

    def writer(filename, vectors, events, delays, limits, base_limits, dpi):
        captured.append(vectors.copy())
        Path(filename).write_bytes(b"GIF-test-only")
        return [100, 80]

    monkeypatch.setattr(a, "_write_gif", writer)
    report = p.animate_parameters(tmp_path / "sample.gif", fps=10, duration=2, random_state=4)
    expected_selection = np.random.default_rng(4).choice(40, size=20, replace=False)
    np.testing.assert_array_equal(report["selected_flat_indices"], expected_selection)
    assert len(set(report["frame_flat_indices"])) == 20
    expected = p.samples[np.array(report["frame_chain_indices"]), np.array(report["frame_draw_indices"])]
    np.testing.assert_array_equal(captured[0], expected)
    np.testing.assert_array_equal(p.samples, old.samples)
    np.testing.assert_array_equal(p.log_posterior, old.log_posterior)
    assert p.metadata == old.metadata and p.events == old.events
    new_rng = np.random.get_state()
    for b, c in zip(old_rng, new_rng):
        np.testing.assert_array_equal(b, c)
    stored = json.loads((tmp_path / "sample.meta.json").read_text())
    assert stored == report
    digest = hashlib.sha256(expected.astype("<f8").tobytes()).hexdigest()
    assert report["selected_vectors_sha256"] == digest
    report2 = p.animate_parameters(tmp_path / "second.gif", fps=10, duration=2, random_state=4)
    assert report2["frame_flat_indices"] == report["frame_flat_indices"]
    assert report2["tour"] == report["tour"]


def test_base_scalar_limits_and_colors_are_from_the_same_draw():
    v = np.array([-2.0, 0.8, -0.4, 1.0, -0.5, 0.2, 4.0])
    bases, effects = a._plot_values(v, 2)
    np.testing.assert_array_equal(bases[:, 0], [-2.0, 1.0, 4.0])
    np.testing.assert_array_equal(effects, [[0, 0.8], [-0.4, 0], [-0.5, 0.2]])
    # Extreme base rates belong to the base scale, not the effect scale.
    e_limits, b_limits = a._limits(np.stack((v, v * 2)), 2)
    assert e_limits == (-1.6, 1.6) and b_limits == (-4.0, 8.0)


def test_native_layout_without_cell_annotations_is_frozen():
    v = np.arange(7, dtype=float) / 5 - 1
    fig, base, effect = a._make_figure(v, ["A", "B"], (-3, 3), (-4, 5), 80)
    try:
        assert not base.axes.texts and not effect.axes.texts
        assert "Dropout" in [t.get_text() for t in base.axes.get_yticklabels()]
        assert base.get_clim() == (-4, 5) and effect.get_clim() == (-3, 3)
        positions = [ax.get_position().bounds for ax in fig.axes]
        b, e = a._plot_values(v + 1, 2)
        base.set_data(b)
        effect.set_data(e)
        fig.canvas.draw()
        assert positions == [ax.get_position().bounds for ax in fig.axes]
        assert base.get_clim() == (-4, 5) and effect.get_clim() == (-3, 3)
        assert len(fig.axes) == 5  # Native base, matrix, right panel and two colorbars.
    finally:
        plt.close(fig)


def test_actual_gif_default_300_frames_timing_loop_and_reproducibility(tmp_path):
    p = posterior(draws=150)
    report = p.animate_parameters(tmp_path / "default.gif", dpi=35)
    with Image.open(tmp_path / "default.gif") as image:
        assert image.n_frames == 300 and image.info["loop"] == 0
        assert list(image.size) == report["pixel_size"]
        delays = [frame.info["duration"] for frame in ImageSequence.Iterator(image)]
    assert delays == report["frame_delays_ms"]
    assert sum(delays) == 10000
    assert report["encoded_mean_fps"] == 30
    assert report["gif_sha256"] == hashlib.sha256((tmp_path / "default.gif").read_bytes()).hexdigest()
    assert not plt.get_fignums()


def test_gif_preserves_repeated_mcmc_states_and_no_palette_flicker(tmp_path):
    p = posterior(draws=5)
    p.samples[:] = 0.1
    report = p.animate_parameters(tmp_path / "duplicates.gif", fps=10, duration=1, dpi=45)
    with Image.open(tmp_path / "duplicates.gif") as image:
        assert image.n_frames == 10  # Not one merged frame with a long delay.
        rgb = [np.asarray(frame.convert("RGB")).copy() for frame in ImageSequence.Iterator(image)]
    assert all(np.array_equal(rgb[0], frame) for frame in rgb)
    assert len(set(report["frame_flat_indices"])) == 10
    assert report["tour"]["tour_cycle_length"] == 0


def test_unchanged_cell_has_identical_gif_pixels_across_frames(tmp_path, monkeypatch):
    p = posterior(draws=5)
    p.samples[..., 1] = 0.234  # Effect A <- B is constant.
    positions = {}
    original = a._make_figure

    def capture(*args, **kwargs):
        fig, base, effects = original(*args, **kwargs)
        x, y = effects.axes.transData.transform((1, 0))
        _width, height = fig.canvas.get_width_height()
        positions["pixel"] = (round(height - y), round(x))
        return fig, base, effects

    monkeypatch.setattr(a, "_make_figure", capture)
    p.animate_parameters(tmp_path / "stable.gif", fps=10, duration=1, dpi=60)
    with Image.open(tmp_path / "stable.gif") as image:
        colors = [np.asarray(frame.convert("RGB"))[positions["pixel"]] for frame in ImageSequence.Iterator(image)]
    assert all(np.array_equal(colors[0], c) for c in colors)


@pytest.mark.parametrize("kind", ["shape", "nonfinite", "missing_scalar", "empty", "object", "events"])
def test_bad_posterior_rejected_before_writing(tmp_path, kind):
    p = posterior()
    if kind == "shape":
        p.samples = p.samples[0]
    if kind == "nonfinite":
        p.samples[0, 0, 0] = np.nan
    if kind == "missing_scalar":
        p.samples = p.samples[..., :-1]
    if kind == "empty":
        p.samples = p.samples[:, :0]
    if kind == "object":
        p.samples = p.samples.astype(object)
    if kind == "events":
        p.events = ["same", "same"]
    with pytest.raises(ValueError):
        p.animate_parameters(tmp_path / "bad.gif", fps=10, duration=1)
    assert not list(tmp_path.iterdir())


def test_too_few_draws_is_not_silently_replicated(tmp_path):
    with pytest.raises(ValueError, match="300 frames.*40 retained"):
        posterior().animate_parameters(tmp_path / "bad.gif")
    assert not list(tmp_path.iterdir())


def test_no_mp4(tmp_path):
    with pytest.raises(ValueError, match="Only GIF"):
        posterior().animate_parameters(tmp_path / "bad.mp4", fps=10, duration=1)


def test_existing_files_protected_and_failed_render_is_clean(tmp_path, monkeypatch):
    p = posterior()
    destination = tmp_path / "keep.gif"
    destination.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        p.animate_parameters(destination, fps=10, duration=1)

    def broken(filename, *args):
        Path(filename).write_bytes(b"partial")
        raise RuntimeError("deliberate test failure")

    monkeypatch.setattr(a, "_write_gif", broken)
    with pytest.raises(RuntimeError):
        p.animate_parameters(destination, fps=10, duration=1, overwrite=True)
    assert destination.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [destination]


def test_saved_posterior_cli_does_not_refit_or_change_source(tmp_path):
    p = posterior(draws=5)
    source = tmp_path / "posterior.npz"
    p.save(source)
    before = source.read_bytes()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "mhn.dmhn.animation",
            str(source),
            "--output",
            str(tmp_path / "cli.gif"),
            "--fps",
            "5",
            "--duration",
            "1",
            "--seed",
            "8",
            "--dpi",
            "40",
        ],
        capture_output=True,
        check=False,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "Saved 5 frames, 1 s per loop" in result.stdout
    assert source.read_bytes() == before
    with Image.open(tmp_path / "cli.gif") as image:
        assert image.n_frames == 5 and image.info["loop"] == 0
    result = subprocess.run(
        [sys.executable, "-m", "mhn.dmhn.animation", str(source), "--output", str(tmp_path / "bad.gif")],
        capture_output=True,
        check=False,
        text=True,
    )
    assert result.returncode == 2
    assert "only 10 retained" in result.stderr
