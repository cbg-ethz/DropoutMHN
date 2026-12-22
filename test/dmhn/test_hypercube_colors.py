"""Color, top-to-bottom geometry, right-hand legend, and painter-order checks."""

import json
import warnings
import xml.etree.ElementTree as ET

import matplotlib
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex, to_rgba

from mhn.hypercube import _event_palette, main
from mhn.model import cMHN, dMHN, oMHN


def fixture(kind="d", n=4):
    rng = np.random.default_rng(618)
    theta = rng.normal(0, 0.8, (n, n))
    events = [f"M_{i}" for i in range(n)]
    if kind == "c":
        model = cMHN(theta, events=events)
    elif kind == "o":
        model = oMHN(np.vstack([theta, rng.normal(size=n)]), events=events)
    else:
        model = dMHN(np.vstack([theta, rng.normal(size=n)]), -0.7, events=events)
    bits = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(np.int32)
    data = np.repeat(bits, (np.arange(1 << n) % 5 + 1), axis=0)
    return model, data


@pytest.mark.parametrize("kind", ["c", "o", "d"])
def test_segments_colors_widths_in_global_ascending_order(kind):
    model, data = fixture(kind)
    ax = model.plot_hypercube_flows(data, min_flow=0)
    info = ax.mhn_hypercube
    g, ids = info.flows, info.draw_order
    expected = np.flatnonzero(info.edge_mask)
    expected = expected[np.argsort(g.flow[expected], kind="stable")]
    np.testing.assert_array_equal(ids, expected)
    assert (np.diff(g.flow[ids]) >= 0).all()
    coll = {c.get_gid(): c for c in ax.collections}
    lines = coll["mhn-flow-edges"]
    observed = [a for a in ax.artists if (a.get_gid() or "").startswith("mhn-flow-observed-")]
    np.testing.assert_allclose(lines.get_linewidths(), 0.12 * g.flow[ids])
    np.testing.assert_allclose(lines.get_colors(), info.event_colors[g.event[ids]])
    np.testing.assert_allclose(
        lines.get_segments(), np.stack([info.coordinates[g.source[ids]], info.coordinates[g.target[ids]]], axis=1)
    )
    assert lines.get_zorder() < coll["mhn-flow-intermediate"].get_zorder()
    assert observed and all(lines.get_zorder() < a.get_zorder() for a in observed)
    assert not info.draw_order.flags.writeable
    assert not info.event_colors.flags.writeable
    assert len(set(map(tuple, info.event_colors))) == g.n_events


@pytest.mark.parametrize("n", [1, 2, 3, 8])
def test_every_edge_points_down_in_data_and_screen_coordinates(n):
    model, _ = fixture(n=n)
    ax = model.plot_hypercube_flows(np.ones((200, n)), min_flow=0)
    ax.figure.canvas.draw()
    info = ax.mhn_hypercube
    g, z = info.flows, info.coordinates
    delta = z[g.target] - z[g.source]
    np.testing.assert_allclose(delta[:, 1], -1 / np.sqrt(n), atol=1e-13)
    screen = ax.transData.transform(z)
    assert np.all(screen[g.target, 1] < screen[g.source, 1])
    assert z[0, 1] == pytest.approx(z[:, 1].max())
    assert not ax.yaxis_inverted()


@pytest.mark.parametrize("threshold", [0.0, 1.0, 5.0, 1e6])
def test_colors_do_not_change_with_cutoff_and_legend_matches_retained_events(threshold):
    model, data = fixture()
    base = model.plot_hypercube_flows(data, min_flow=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        ax = model.plot_hypercube_flows(data, min_flow=threshold)
    info = ax.mhn_hypercube
    np.testing.assert_array_equal(info.event_colors, base.mhn_hypercube.event_colors)
    np.testing.assert_array_equal(info.flows.flow, base.mhn_hypercube.flows.flow)
    indices = sorted(set(info.flows.event[info.draw_order].tolist()))
    legend = ax.get_legend()
    if indices:
        assert [t.get_text() for t in legend.get_texts()] == [model.events[i] for i in indices]
        assert len(legend.legend_handles) == len(indices)
        for handle, i in zip(legend.legend_handles, indices):
            np.testing.assert_allclose(to_rgba(handle.get_color()), info.event_colors[i])
        assert not legend.get_frame_on()
        assert legend.get_title().get_text() == ""
        assert len({h.get_linewidth() for h in legend.legend_handles}) == 1
    else:
        assert legend is None
    assert not ax.texts
    assert not info.labels


@pytest.mark.parametrize("n", [1, 8, 10, 12, 16])
def test_default_palette_has_one_distinct_opaque_color_per_event(n):
    p = _event_palette([str(i) for i in range(n)])
    assert p.shape == (n, 4)
    assert np.all(p[:, 3] == 1)
    assert len(np.unique(p[:, :3], axis=0)) == n


def test_supplied_colors_and_legend_size():
    model, data = fixture(n=3)
    colors = {model.events[2]: "#8844bb", model.events[0]: "#336699", model.events[1]: "#ee7733"}
    ax = model.plot_hypercube_flows(data, min_flow=0, event_colors=colors, label_size=13)
    np.testing.assert_allclose(ax.mhn_hypercube.event_colors, [to_rgba(colors[e]) for e in model.events])
    assert all(t.get_fontsize() == 13 for t in ax.get_legend().get_texts())
    ax2 = model.plot_hypercube_flows(data, min_flow=0, event_colors=[colors[e] for e in model.events])
    np.testing.assert_array_equal(ax2.mhn_hypercube.event_colors, ax.mhn_hypercube.event_colors)
    assert not ax.texts


@pytest.mark.parametrize(
    "colors",
    [
        ["red"],
        ["red", "red", "blue"],
        ["red", "none", "blue"],
        ["red", "invalid-color", "blue"],
        {"unknown": "red"},
        ["red", "blue", (np.nan, 0, 0, 1)],
    ],
)
def test_invalid_colors_refused(colors):
    model, data = fixture(n=3)
    with pytest.raises(ValueError, match="event_colors"):
        model.plot_hypercube_flows(data, event_colors=colors)


def test_supplied_plane_is_rotated_not_deformed():
    model, data = fixture(n=4)
    a = np.array([-1.3, -0.4, 0.35, 1.1])
    a -= a.mean()
    a /= np.linalg.norm(a)
    ax = model.plot_hypercube_flows(data, min_flow=0, vertical_weights=a)
    info = ax.mhn_hypercube
    bits = (np.arange(16)[:, None] >> np.arange(4)) & 1
    old = (bits - 0.5) @ np.vstack([np.ones(4) / 2, a]).T
    np.testing.assert_allclose(info.coordinates, np.c_[old[:, 1], -old[:, 0]], atol=1e-14)
    np.testing.assert_allclose(info.projection @ info.projection.T, np.eye(2), atol=1e-14)


def test_external_legend_fits_default_figure_and_tight_export(tmp_path):
    model, data = fixture(n=8)
    model.events = ["Mutation " + str(i) + " (long label)" for i in range(8)]
    ax = model.plot_hypercube_flows(data, min_flow=0)
    for shape in [(10, 10), (12, 8), (8, 12)]:
        ax.figure.set_size_inches(shape)
        ax.figure.canvas.draw()
        legend_box = ax.get_legend().get_window_extent()
        axes_box = ax.get_window_extent()
        assert legend_box.x0 > axes_box.x1
        assert legend_box.x1 < ax.figure.bbox.x1
        assert legend_box.y0 > 0
        assert legend_box.y1 < ax.figure.bbox.y1
    ax.figure.savefig(tmp_path / "colors.png", bbox_inches="tight")
    assert (tmp_path / "colors.png").stat().st_size > 1000


def test_actual_raster_crossing_renders_thicker_color_on_top(tmp_path):
    model, data = fixture(n=4)
    ax = model.plot_hypercube_flows(data, min_flow=0, edge_scale=10)
    info = ax.mhn_hypercube
    lines = next(c for c in ax.collections if c.get_gid() == "mhn-flow-edges")
    segments = np.asarray(lines.get_segments())
    widths, colors = np.asarray(lines.get_linewidths()), lines.get_colors()
    events = info.flows.event[info.draw_order]
    crossing = None
    for j in range(len(segments)):
        for k in range(j + 1, len(segments)):
            if widths[j] < 5 or widths[k] < 10 or widths[k] < widths[j] * 1.2 or events[k] >= events[j]:
                continue  # This also catches accidental grouping by color/event.
            a, b = segments[j]
            c, d = segments[k]
            matrix = np.column_stack((b - a, -(d - c)))
            if abs(np.linalg.det(matrix)) < 1e-9:
                continue
            t, u = np.linalg.solve(matrix, c - a)
            if 0.2 < t < 0.8 and 0.2 < u < 0.8:
                crossing = j, k, a + t * (b - a)
                break
        if crossing:
            break
    assert crossing is not None
    j, k, point = crossing
    # Isolate two actual plot segments, preserving their production draw order,
    # colors and widths so unrelated vertices/third edges cannot cover the pixel.
    lines.set_segments(segments[[j, k]])
    lines.set_colors(colors[[j, k]])
    lines.set_linewidths(widths[[j, k]])
    for c in ax.collections:
        if c is not lines:
            c.set_visible(False)
    ax.figure.canvas.draw()
    buffer = np.asarray(ax.figure.canvas.buffer_rgba())
    x, y = np.rint(ax.transData.transform(point)).astype(int)
    pixel = buffer[buffer.shape[0] - 1 - y, x, :3]
    np.testing.assert_allclose(pixel, np.rint(255 * colors[k, :3]), atol=2)
    ax.figure.savefig(tmp_path / "crossing.png")


def test_svg_preserves_global_edge_painter_order(tmp_path):
    model, data = fixture(n=4)
    ax = model.plot_hypercube_flows(data, min_flow=0)
    path = tmp_path / "flow.svg"
    with matplotlib.rc_context({"svg.fonttype": "none"}):
        ax.figure.savefig(path, bbox_inches="tight")
    tree = ET.parse(path)
    group = next(el for el in tree.iter() if el.get("id") == "mhn-flow-edges")
    drawn_paths = [el for el in group if el.tag.endswith("path")]
    info, g = ax.mhn_hypercube, ax.mhn_hypercube.flows
    assert len(drawn_paths) == len(info.draw_order)
    for el, k in zip(drawn_paths, info.draw_order):
        assert "stroke: " + to_hex(info.event_colors[g.event[k]]) in el.get("style")
    assert all(
        "mhn-flow-event-" not in el.get("id", "") or el.get("id") == "mhn-flow-event-legend" for el in tree.iter()
    )


def test_cli_metadata_has_orientation_colors_draw_order(tmp_path):
    model, data = fixture(n=3)
    mpath, dpath, out = tmp_path / "model.json", tmp_path / "patients.csv", tmp_path / "plot.png"
    model.save(mpath)
    pd.DataFrame(data, columns=model.events).to_csv(dpath, index=False)
    assert main([str(mpath), str(dpath), "--output", str(out), "--min-flow", "0"]) == 0
    report = json.loads(out.with_suffix(".meta.json").read_text())
    assert report["orientation"] == "top-to-bottom"
    assert report["legend_events"] == model.events
    assert list(report["event_colors"]) == model.events
    assert report["label_edges"] == {}
    g = model.hypercube_flows(data)
    order = np.asarray(report["edge_draw_order"])
    assert np.all(np.diff(g.flow[order]) >= 0)
    assert len(order) == report["drawn_edges"]
    assert out.stat().st_size > 1000
