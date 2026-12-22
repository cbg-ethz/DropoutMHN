"""Test panel geometry and frame alignment for the combined animation."""

import copy
import inspect
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image

from mhn.dmhn import Posterior
from mhn.dmhn import combined_animation as c
from mhn.dmhn import hypercube_animation as h
from mhn.dmhn.animation import _limits, _plot_values

from ._fixtures import animation_data


def opts():
    return {
        "dpi": 60,
        "layout_seed": 42,
        "vertex_scale": 12,
        "edge_scale": 0.12,
        "dot_size": 6,
        "label_size": 9,
        "vertical_weights": None,
        "event_colors": None,
        "figsize": None,
    }


@pytest.mark.parametrize("n,height", [(1, 180), (3, 240), (8, 400), (16, 480)])
def test_bottom_colorbars_are_side_by_side_and_below_all_event_labels(n, height):
    p, _ = animation_data(n, draws=6)
    vectors = p.samples.reshape(-1, p.samples.shape[-1])
    pc = c._FixedParameterCanvas(vectors, p.events, dpi=100, height_pixels=height)
    fig = pc.figure
    assert fig._suptitle is None
    assert not fig.texts
    assert all(ax.get_title(loc=loc) == "" for ax in fig.axes for loc in ("left", "center", "right"))
    assert len(fig.axes) == 4
    heat = pc.effect_image.axes.get_window_extent()
    base = pc.base_image.axes.get_window_extent()
    renderer = fig.canvas.get_renderer()
    matrix_label_bottom = min(ax.get_tightbbox(renderer).y0 for ax in (pc.base_image.axes, pc.effect_image.axes))
    bars = [pc.base_bar, pc.effect_bar]
    bb = [bar.ax.get_window_extent() for bar in bars]
    assert bb[0].y0 == pytest.approx(bb[1].y0)
    assert bb[0].y1 == pytest.approx(bb[1].y1)
    assert bb[0].x1 < bb[1].x0
    assert max(b.y1 for b in bb) < matrix_label_bottom
    assert all(bar.orientation == "horizontal" for bar in bars)
    assert [bar.ax.get_xlabel() for bar in bars] == ["Log base rate", "Log effect"]
    assert heat.height == pytest.approx(height, abs=1e-7)
    assert heat.height == pytest.approx(base.height)
    assert base.width == pytest.approx(heat.width / n)
    # Same row/column cell dimension (no rectangular matrix distortion).
    assert heat.height / (n + 1) == pytest.approx(heat.width / n)
    for ax in fig.axes:
        bounds = ax.get_tightbbox(renderer)
        assert bounds.x0 >= 0 and bounds.y0 >= 0
        assert bounds.x1 <= fig.bbox.x1 and bounds.y1 <= fig.bbox.y1
    pc.close()


@pytest.mark.parametrize("dpi", [60, 96, 150])
def test_relative_heatmap_height_independent_of_parameter_dpi(dpi):
    p, _ = animation_data(draws=6)
    pc = c._FixedParameterCanvas(p.samples.reshape(-1, 13), p.events, dpi=dpi, height_pixels=251.75)
    assert pc.matrix_height_pixels == pytest.approx(251.75, abs=1e-8)
    assert pc.report["dpi"] == dpi
    pc.close()


def test_matrix_scales_labels_and_norms_are_fixed_and_correct_per_draw():
    p, _ = animation_data(draws=6)
    vec = p.samples.reshape(-1, 13)
    pc = c._FixedParameterCanvas(vec, p.events, dpi=80, height_pixels=280)
    size = pc.pixel_size.copy()
    geometry = pc._geometry
    ranges = _limits(vec, 3)
    assert tuple(pc.effect_image.get_clim()) == ranges[0]
    assert tuple(pc.base_image.get_clim()) == ranges[1]
    for b in vec:
        rgb = pc.draw_sample(b)
        ref_base, ref_effect = _plot_values(b, 3)
        np.testing.assert_array_equal(pc.base_image.get_array(), ref_base)
        np.testing.assert_array_equal(pc.effect_image.get_array(), ref_effect)
        assert pc.base_image.get_array()[-1, 0] == b[-1]  # dropout base rate
        assert tuple(pc.effect_image.get_clim()) == ranges[0]
        assert tuple(pc.base_image.get_clim()) == ranges[1]
        assert pc._geometry_key() == geometry
        assert rgb.shape == (size[1], size[0], 3)
    pc.close()


def test_arbitrary_local_title_is_removed_without_string_matching(monkeypatch):
    old = c._make_figure

    def titled(*args, **kwargs):
        fig, base, effects = old(*args, **kwargs)
        fig.suptitle("My local title, unrelated to your default")
        fig.text(0.5, 0.98, "Second arbitrary figure title")
        base.axes.set_title("Other title on the left", loc="left")
        effects.axes.set_title("Yet another title", loc="right")
        return fig, base, effects

    monkeypatch.setattr(c, "_make_figure", titled)
    p, _ = animation_data(draws=6)
    pc = c._FixedParameterCanvas(p.samples.reshape(-1, 13), p.events, dpi=80)
    assert pc.report["title"] is None
    strings = [x.get_text() for x in pc.figure.findobj() if hasattr(x, "get_text")]
    assert not any("title" in t.lower() for t in strings)
    assert "Log effect" in strings and "Log base rate" in strings
    assert set(p.events).issubset(set(strings))
    pc.close()


def test_long_mutation_names_and_colorbar_labels_remain_inside_panel():
    p, _ = animation_data(3, draws=6)
    p.events = ["Mutation alpha (a rather long name)", "Beta-123456789", "G_amma"]
    pc = c._FixedParameterCanvas(p.samples.reshape(-1, 13), p.events, dpi=100, height_pixels=250)
    renderer = pc.figure.canvas.get_renderer()
    for ax in pc.figure.axes:
        bounds = ax.get_tightbbox(renderer)
        assert 0 <= bounds.x0 < bounds.x1 <= pc.pixel_size[0]
        assert 0 <= bounds.y0 < bounds.y1 <= pc.pixel_size[1]
    pc.close()


@pytest.mark.parametrize(
    "left_shape,right_shape,lc,rc",
    [
        ((100, 60, 3), (200, 90, 3), 40, 105),
        ((300, 50, 3), (200, 80, 3), 180, 65),
        ((200, 70, 3), (200, 70, 3), 85.25, 90.15),
    ],
)
def test_composition_centers_plot_anchors_and_never_resizes_panels(left_shape, right_shape, lc, rc):
    rng = np.random.default_rng(1)
    left = rng.integers(0, 255, left_shape, dtype=np.uint8)
    right = rng.integers(0, 255, right_shape, dtype=np.uint8)
    out = c._compose_rgb(left, right, 17, left_center_y=lc, right_center_y=rc)
    size, lxy, rxy = c._panel_positions(left.shape[:2][::-1], right.shape[:2][::-1], 17, lc, rc)
    assert abs(lxy[1] + lc - rxy[1] - rc) <= 0.5
    assert out.shape == (size[1], size[0], 3)
    np.testing.assert_array_equal(out[lxy[1] : lxy[1] + left.shape[0], : left.shape[1]], left)
    np.testing.assert_array_equal(out[rxy[1] : rxy[1] + right.shape[0], rxy[0] : rxy[0] + right.shape[1]], right)
    assert np.all(out[:, left.shape[1] : rxy[0]] == 255)


@pytest.mark.parametrize("scale", [0.25, 0.45, 0.7])
def test_export_scale_and_alignment_with_unchanged_hypercube_tour(tmp_path, scale):
    p, data = animation_data(3, draws=6)
    r = p.animate_combined(
        data,
        tmp_path / f"scale-{scale}.gif",
        fps=2,
        duration=2,
        parameter_dpi=70,
        hypercube_dpi=60,
        random_state=7,
        layout_seed=42,
        matrix_scale=scale,
    )
    assert r["matrix_scale"] == scale
    assert r["actual_matrix_scale"] == pytest.approx(scale, abs=1e-10)
    assert abs(r["vertical_alignment_error_pixels"]) <= 0.5
    assert r["parameter_panel"]["title"] is None
    assert r["hypercube_panel"]["min_flow"] == 0
    plan = h._prepare_plan(p.samples, p.events, data, 4, np.random.default_rng(7))
    assert r["frame_flat_indices"] == plan.selected_indices[plan.tour_order].tolist()
    assert r["edge_draw_order"] == plan.flows.relevant_ids[plan.painter_order].tolist()
    np.testing.assert_array_equal(r["posterior_mean_edge_flows"], plan.flows.mean_flows)
    with Image.open(r["gif"]) as image:
        assert image.n_frames == 4
        assert image.size == tuple(r["pixel_size"])
        assert image.info["loop"] == 0
        delays = []
        for k in range(image.n_frames):
            image.seek(k)
            delays.append(image.info["duration"])
        assert delays == r["frame_delays_ms"]
    saved = json.loads(Path(r["metadata_file"]).read_text())
    assert saved["matrix_scale"] == scale
    assert saved["parameter_panel_offset_pixels"] == r["parameter_panel_offset_pixels"]


def test_matrix_scale_does_not_change_hypercube_geometry_or_frame_provenance(tmp_path):
    p, data = animation_data(3, draws=6)
    sample_before = p.samples.copy()
    meta_before = copy.deepcopy(p.metadata)
    x_before = data.copy()
    kwargs = {
        "fps": 2,
        "duration": 2,
        "random_state": 3,
        "layout_seed": 42,
        "parameter_dpi": 50,
        "hypercube_dpi": 50,
    }
    r1 = p.animate_combined(data, tmp_path / "first.gif", matrix_scale=0.3, **kwargs)
    r2 = p.animate_combined(data, tmp_path / "second.gif", matrix_scale=0.6, **kwargs)
    for key in (
        "selected_flat_indices",
        "tour_order",
        "frame_flat_indices",
        "tour",
        "posterior_mean_edge_flows",
        "edge_draw_order",
        "frame_delays_ms",
        "selected_parameters_sha256",
        "frame_log_flows_sha256",
        "hypercube_panel",
    ):
        assert r1[key] == r2[key], key
    assert r1["parameter_panel"]["heatmap_height_pixels"] * 2 == pytest.approx(
        r2["parameter_panel"]["heatmap_height_pixels"]
    )
    np.testing.assert_array_equal(sample_before, p.samples)
    np.testing.assert_array_equal(data, x_before)
    assert meta_before == p.metadata


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf"), True, None, "oops"])
def test_bad_scale_fails_before_preparing_flows(monkeypatch, tmp_path, bad):
    p, x = animation_data(draws=6)

    def fail(*args, **kwargs):
        pytest.fail("Flow computation should not start")

    monkeypatch.setattr(c, "_prepare_plan", fail)
    with pytest.raises(ValueError, match="matrix_scale"):
        p.animate_combined(x, tmp_path / "bad.gif", matrix_scale=bad, fps=2, duration=2)
    assert not list(tmp_path.iterdir())


def test_repeated_samples_are_preserved_as_separate_gif_frames(tmp_path):
    p, x = animation_data(2, draws=6)
    p.samples[:] = p.samples[0, 0]
    with pytest.warns(UserWarning, match="identical"):
        r = p.animate_combined(
            x, tmp_path / "repeat.gif", fps=3, duration=2, parameter_dpi=60, hypercube_dpi=60, matrix_scale=0.4
        )
    with Image.open(r["gif"]) as gif:
        assert gif.n_frames == 6
        first = np.asarray(gif.convert("RGB")).copy()
        for k in range(1, 6):
            gif.seek(k)
            np.testing.assert_array_equal(gif.convert("RGB"), first)
    assert len(set(r["frame_flat_indices"])) == 6


def test_parameter_failure_closes_previously_constructed_hypercube(monkeypatch, tmp_path):
    p, x = animation_data(2, draws=6)

    def fail(*args, **kwargs):
        raise ValueError("deliberate parameter creation failure")

    monkeypatch.setattr(c, "_FixedParameterCanvas", fail)
    before = set(plt.get_fignums())
    with pytest.raises(ValueError, match="deliberate"):
        p.animate_combined(x, tmp_path / "fail.gif", fps=2, duration=2, hypercube_dpi=50)
    assert set(plt.get_fignums()) == before
    assert not list(tmp_path.iterdir())


def test_default_arguments_and_oversized_request():
    assert inspect.signature(c.animate_combined).parameters["matrix_scale"].default == 0.35
    assert inspect.signature(Posterior.animate_combined).parameters["matrix_scale"].default == 0.35
    p, _ = animation_data(draws=6)
    before = set(plt.get_fignums())
    with pytest.raises(ValueError, match="too large"):
        c._FixedParameterCanvas(p.samples.reshape(-1, 13), p.events, dpi=60, height_pixels=100000)
    assert set(plt.get_fignums()) == before


def test_cli_accepts_scale_and_own_sidecar_as_layout_input(tmp_path):
    import pandas as pd

    p, x = animation_data(2, draws=6)
    pp, xp = tmp_path / "p.npz", tmp_path / "x.csv"
    p.save(pp)
    pd.DataFrame(x, columns=p.events).to_csv(xp, index=False)
    common = [
        str(pp),
        str(xp),
        "--fps",
        "2",
        "--duration",
        "1",
        "--seed",
        "1",
        "--parameter-dpi",
        "50",
        "--hypercube-dpi",
        "50",
    ]
    first, second = tmp_path / "first.gif", tmp_path / "second.gif"
    assert c.main(common + ["--output", str(first), "--matrix-scale", ".3"]) == 0
    assert (
        c.main(
            common
            + [
                "--output",
                str(second),
                "--matrix-scale",
                ".5",
                "--layout-from",
                str(first.with_suffix(".meta.json")),
            ]
        )
        == 0
    )
    a = json.loads(first.with_suffix(".meta.json").read_text())
    b = json.loads(second.with_suffix(".meta.json").read_text())
    assert a["matrix_scale"] == 0.3 and b["matrix_scale"] == 0.5
    np.testing.assert_allclose(a["hypercube_panel"]["projection"], b["hypercube_panel"]["projection"])


def test_each_matrix_frame_is_the_same_stored_draw_as_its_hypercube(monkeypatch, tmp_path):
    p, x = animation_data(3, draws=6)
    left_calls, right_calls = [], []
    left_orig = c._FixedParameterCanvas.draw_sample
    right_orig = h._FixedHypercubeCanvas.draw_sample

    def left(self, vector):
        left_calls.append(np.array(vector, copy=True))
        return left_orig(self, vector)

    def right(self, position):
        right_calls.append(self.plan.selected_parameters[position].copy())
        return right_orig(self, position)

    monkeypatch.setattr(c._FixedParameterCanvas, "draw_sample", left)
    monkeypatch.setattr(h._FixedHypercubeCanvas, "draw_sample", right)
    r = p.animate_combined(
        x,
        tmp_path / "sync.gif",
        fps=2,
        duration=2,
        parameter_dpi=50,
        hypercube_dpi=50,
        matrix_scale=0.4,
        random_state=4,
    )
    # Includes both fixed-palette preparation and actual exported frame sequence.
    np.testing.assert_array_equal(left_calls, right_calls)
    expected = p.samples.reshape(-1, p.samples.shape[-1])[r["frame_flat_indices"]]
    np.testing.assert_array_equal(left_calls[-r["n_frames"] :], expected)


def test_failed_export_does_not_replace_existing_outputs(monkeypatch, tmp_path):
    p, x = animation_data(2, draws=6)
    out = tmp_path / "old.gif"
    meta = out.with_suffix(".meta.json")
    out.write_bytes(b"original GIF placeholder")
    meta.write_text("original metadata")

    def failure(*args, **kwargs):
        raise RuntimeError("deliberate writer failure")

    monkeypatch.setattr(c, "_write_gif", failure)
    with pytest.raises(RuntimeError, match="deliberate"):
        p.animate_combined(x, out, fps=2, duration=1, overwrite=True)
    assert out.read_bytes() == b"original GIF placeholder"
    assert meta.read_text() == "original metadata"
    assert len(list(tmp_path.iterdir())) == 2
