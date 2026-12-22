"""Counts-only balance, exact plane, count legibility, and rendered clearance."""

import json
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.patches import Circle
from matplotlib.text import Text

from mhn._hypercube_layout import balanced_order, event_vertex_weights
from mhn.hypercube import main
from mhn.model import cMHN, dMHN, oMHN


def fixture(n=4):
    rng = np.random.default_rng(763)
    model = dMHN(rng.normal(0, 0.5, (n + 1, n)), -1, [f"M{i + 1}" for i in range(n)])
    bits = (np.arange(1 << n)[:, None] >> np.arange(n)) & 1
    data = np.repeat(bits, np.arange(1 << n) % 4 + 1, axis=0)
    return model, data, bits


def markers(ax):
    return [a for a in ax.artists if (a.get_gid() or "").startswith("mhn-flow-observed-")]


def parts(marker):
    children = marker.offsetbox.get_children()
    return next(a for a in children if isinstance(a, Circle)), next(a for a in children if isinstance(a, Text))


@pytest.mark.parametrize("n", [1, 2, 3, 8])
def test_vertex_weight_formula_without_any_edge_input(n):
    _, data, bits = fixture(n)
    counts = np.bincount(data @ (1 << np.arange(n)), minlength=1 << n)
    actual = event_vertex_weights(counts, bits)
    np.testing.assert_array_equal(actual, data.sum(axis=0))
    # The helper also works for future noninteger vertex weights, with no model.
    custom = np.arange(1 << n) / 7.0
    np.testing.assert_allclose(
        event_vertex_weights(custom, bits),
        [sum(custom[s] for s in range(1 << n) if s & (1 << i)) for i in range(n)],
    )


def test_balance_ties_are_exact_counts_then_input_order():
    np.testing.assert_array_equal(balanced_order([9, 9, 30, 0, 9]), [2, 0, 1, 4, 3])


@pytest.mark.parametrize("kind", ["c", "o", "d"])
def test_full_event_flow_equals_vertex_weight_but_is_not_used_for_balancing(kind):
    model, data, bits = fixture(4)
    if kind == "c":
        model = cMHN(model.log_theta[:-1], events=model.events)
    if kind == "o":
        model = oMHN(model.log_theta, events=model.events)
    g = model.hypercube_flows(data)
    weights = event_vertex_weights(g.counts, bits)
    np.testing.assert_allclose(np.bincount(g.event, weights=g.flow, minlength=4), weights, atol=1e-12)
    # Replace flows with arbitrary positive values. At zero cutoff support stays
    # fixed. The plane must not depend on flows or visits in ANY computation.
    altered = replace(g, flow=np.linspace(0.01, 10, len(g.flow)), log_visits=np.ones_like(g.log_visits) * 900)
    a = g.plot(min_flow=0)
    b = altered.plot(min_flow=0)
    np.testing.assert_array_equal(a.mhn_hypercube.projection, b.mhn_hypercube.projection)
    np.testing.assert_array_equal(b.mhn_hypercube.event_vertex_weights, data.sum(axis=0))
    assert b.mhn_hypercube.report()["event_balance_source"] == "empirical_vertex_counts"


@pytest.mark.parametrize("n", [2, 3, 4, 8])
def test_final_balanced_plane_is_single_orthographic_projection(n):
    model, _, bits = fixture(n)
    # A sparse observed support plus a fully mutated patient tests hidden/visible
    # intermediate states without enlarging a fully numbered eight-cube.
    data = np.vstack([np.eye(n, dtype=int), np.ones((1, n)), np.zeros((1, n))])
    a = model.plot_hypercube_flows(data, min_flow=0)
    info = a.mhn_hypercube
    P, z, g = info.projection, info.coordinates, info.flows
    np.testing.assert_allclose(P @ P.T, np.eye(2), atol=3e-14)
    np.testing.assert_allclose(z, (bits - 0.5) @ P.T, atol=1e-14)
    np.testing.assert_allclose(z[g.target] - z[g.source], P[:, g.event].T, atol=1e-14)
    np.testing.assert_allclose(z[:, 1], (n / 2 - bits.sum(axis=1)) / np.sqrt(n), atol=1e-14)
    screen = a.transData.transform(z)
    assert (screen[g.target, 1] < screen[g.source, 1]).all()
    # Circle centers are the projected genotypes, NOT adjusted label coordinates.
    a.figure.canvas.draw()
    for marker in markers(a):
        s = int(marker.get_gid().rsplit("-", 1)[1])
        box = marker.offsetbox.get_window_extent(a.figure.canvas.get_renderer())
        np.testing.assert_allclose([box.x0 + box.width / 2, box.y0 + box.height / 2], screen[s], atol=1e-8)
    assert info.report()["individual_vertices_moved"] is False


def test_heaviest_events_receive_smallest_absolute_lateral_slopes():
    model, _, _ = fixture(8)
    data = np.concatenate([np.repeat(np.eye(8, dtype=int)[i : i + 1], 80 - 9 * i, axis=0) for i in range(8)])
    a = model.plot_hypercube_flows(data, min_flow=0)
    info = a.mhn_hypercube
    expected = balanced_order(data.sum(axis=0))
    np.testing.assert_array_equal(np.argsort(np.abs(info.projection[0]), kind="stable"), expected)
    assert not info.event_vertex_weights.flags.writeable


@pytest.mark.parametrize("dpi", [72, 100, 240])
@pytest.mark.parametrize("font", [7, 9, 14])
def test_all_counts_fit_inside_same_circle_at_common_font(dpi, font):
    model = dMHN(np.zeros((3, 2)), -1, ["A", "B"])
    data = np.array([[0, 0]] * 1 + [[1, 0]] * 9 + [[0, 1]] * 12 + [[1, 1]] * 114)
    fig, a = plt.subplots(figsize=(10, 10), dpi=dpi)
    model.plot_hypercube_flows(data, min_flow=0, label_size=font, ax=a)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    radii = []
    strings = []
    for marker in markers(a):
        patch, text = parts(marker)
        box = patch.get_window_extent(renderer)
        radii.append(box.width / 2)
        assert box.width == pytest.approx(box.height)
        assert text.get_fontsize() == font
        tx = text.get_window_extent(renderer)
        center = np.array([box.x0 + box.width / 2, box.y0 + box.height / 2])
        corners = np.array([[tx.x0, tx.y0], [tx.x0, tx.y1], [tx.x1, tx.y0], [tx.x1, tx.y1]])
        assert np.max(np.linalg.norm(corners - center, axis=1)) < box.width / 2
        strings.append(text.get_text())
    assert strings == ["1", "9", "12", "114"]
    assert radii[0] < radii[2] < radii[3]
    assert radii[0] == pytest.approx(radii[1])
    assert not a.texts  # No edge/genotype annotations outside numbered markers.


def test_equal_digit_counts_have_equal_marker_sizes_when_text_width_matches():
    model = dMHN(np.zeros((3, 2)), -1)
    a = model.plot_hypercube_flows(np.array([[1, 0]] * 2 + [[1, 1]] * 8), min_flow=0)
    b = model.plot_hypercube_flows(np.array([[1, 0]] * 8 + [[1, 1]] * 2), min_flow=0)
    assert abs(a.mhn_hypercube.ellipse_major[1] - b.mhn_hypercube.ellipse_major[1]) < 0.2
    assert abs(a.mhn_hypercube.ellipse_major[3] - b.mhn_hypercube.ellipse_major[3]) < 0.2


def test_vertex_scale_is_minimum_diameter_not_patient_multiplier():
    model, data, _ = fixture(3)
    a = model.plot_hypercube_flows(data, min_flow=0, vertex_scale=24)
    assert np.min(a.mhn_hypercube.ellipse_major[a.mhn_hypercube.flows.counts > 0]) >= 24
    assert min(parts(marker)[0].radius for marker in markers(a)) == pytest.approx(12)


def test_legacy_ellipse_keyword_warns_and_does_not_change_geometry():
    model, data, _ = fixture(3)
    with pytest.warns(DeprecationWarning, match="ellipse_aspect is ignored"):
        a = model.plot_hypercube_flows(data, min_flow=0, ellipse_aspect=2.4)
    assert all(parts(marker)[0].width == parts(marker)[0].height for marker in markers(a))


def test_supplied_plane_not_reordered_and_original_data_untouched():
    model, data, _ = fixture(4)
    before, events, theta = data.copy(), model.events.copy(), model.log_theta.copy()
    given = np.array([-1.3, -0.4, 0.35, 1.1])
    given -= given.mean()
    given /= np.linalg.norm(given)
    a = model.plot_hypercube_flows(data, min_flow=0, vertical_weights=given)
    np.testing.assert_allclose(a.mhn_hypercube.projection[0], given, atol=1e-14)
    np.testing.assert_array_equal(model.log_theta, theta)
    np.testing.assert_array_equal(data, before)
    assert model.events == events


def test_supplied_colliding_plane_refused_not_jittered():
    model, data, _ = fixture(4)
    with pytest.raises(ValueError, match="overlapping vertices"):
        model.plot_hypercube_flows(data, min_flow=0, vertical_weights=[0, 1, 2, 3])


def test_caller_axes_not_enlarged_and_remaining_overlaps_reported():
    model, data, _ = fixture(4)
    fig, a = plt.subplots(figsize=(2, 2))
    with pytest.warns(UserWarning, match="Numbered circles overlap"):
        model.plot_hypercube_flows(data, min_flow=0, ax=a)
    np.testing.assert_array_equal(fig.get_size_inches(), [2, 2])
    r = a.mhn_hypercube.report()
    assert r["numbered_vertex_overlap_count"] > 0
    assert r["suggested_uniform_enlargement"] > 1
    assert not r["automatically_enlarged"]
    assert r["screen_preserves_orthographic_aspect"]


def test_actual_spacing_is_rechecked_after_resize():
    model, data, _ = fixture(4)
    a = model.plot_hypercube_flows(data, min_flow=0)
    info = a.mhn_hypercube
    z = info.coordinates.copy()
    assert info.report()["numbered_vertex_overlap_count"] == 0
    a.figure.set_size_inches(2, 2)
    with pytest.warns(UserWarning, match="Numbered circles overlap"):
        a.figure.canvas.draw()
    assert info.report()["numbered_vertex_overlap_count"] > 0
    np.testing.assert_array_equal(info.coordinates, z)


def test_nonlinear_axes_refused():
    model, data, _ = fixture(3)
    _fig, a = plt.subplots()
    a.set_xscale("log")
    with pytest.raises(ValueError, match="linear axes"):
        model.plot_hypercube_flows(data, ax=a)


def test_default_enlargement_preserves_projection_and_label_size():
    model, data, _ = fixture(4)
    # Large markers force an enlargement without any precomputed results.
    a = model.plot_hypercube_flows(data, min_flow=0, vertex_scale=120)
    r = a.mhn_hypercube.report()
    assert r["automatically_enlarged"]
    assert r["numbered_vertex_overlap_count"] == 0
    assert r["figure_size_inches"][0] == pytest.approx(r["figure_size_inches"][1])
    assert r["count_font_size_points"] == 9
    assert r["screen_preserves_orthographic_aspect"]
    np.testing.assert_allclose(a.mhn_hypercube.projection @ a.mhn_hypercube.projection.T, np.eye(2), atol=1e-14)


def test_cli_writes_empirical_weights_and_live_geometry(tmp_path):
    model, data, _ = fixture(3)
    mp, dp, out = tmp_path / "model.json", tmp_path / "data.csv", tmp_path / "plot.svg"
    model.save(mp)
    pd.DataFrame(data, columns=model.events).to_csv(dp, index=False)
    assert main([str(mp), str(dp), "--output", str(out), "--figsize", "10", "10", "--min-flow", "0"]) == 0
    report = json.loads(out.with_suffix(".meta.json").read_text())
    assert report["event_vertex_weights"] == data.sum(axis=0).tolist()
    assert report["event_balance_source"] == "empirical_vertex_counts"
    assert report["observed_marker"] == "circle"
    assert report["screen_preserves_orthographic_aspect"]
    assert not report["individual_vertices_moved"]
    assert report["numbered_vertex_overlap_count"] == 0
    assert "<text" in out.read_text()
