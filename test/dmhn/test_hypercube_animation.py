"""Fixed geometry, full mean flows, Hellinger tours, provenance and GIF encoding."""

import copy
import hashlib
import itertools
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import GifImagePlugin, Image
from scipy.spatial.distance import pdist, squareform

from mhn.dmhn import _hypercube_animation_flows as f
from mhn.dmhn import animation, dMHN
from mhn.dmhn import hypercube_animation as a

from ._fixtures import animation_data


def graph_for(p, data, k=0):
    b = p.samples.reshape(-1, p.samples.shape[-1])[k]
    return dMHN(b[:-1].reshape(p.n_events + 1, p.n_events), b[-1], p.events).hypercube_flows(data)


def plan_for(n=3, frames=6):
    p, data = animation_data(n)
    return p, data, a._prepare_plan(p.samples, p.events, data, frames, np.random.default_rng(24))


def options(**kwargs):
    return {
        "dpi": 72,
        "layout_seed": 42,
        "vertex_scale": 12,
        "edge_scale": 0.12,
        "dot_size": 4,
        "label_size": 9,
        "vertical_weights": None,
        "event_colors": None,
        "figsize": None,
    } | kwargs


@pytest.mark.parametrize("n", [1, 2, 3, 4, 8])
def test_batched_flows_match_existing_individual_draw_calculations(n):
    p, data = animation_data(n, chains=1, draws=5)
    g = graph_for(p, data)
    logs = f.log_flow_batch(p.samples[0], g)
    for k in range(5):
        reference = graph_for(p, data, k)
        np.testing.assert_allclose(np.exp(logs[k]), reference.flow, rtol=4e-13, atol=4e-13)
        np.testing.assert_array_equal(np.isfinite(logs[k]), reference.relevant)


def test_batched_flow_conservation_at_every_node_and_for_each_event():
    p, x = animation_data(n=4)
    g = graph_for(p, x)
    for flows in np.exp(f.log_flow_batch(p.samples[0], g)):
        incoming = np.bincount(g.target, weights=flows, minlength=len(g.counts))
        outgoing = np.bincount(g.source, weights=flows, minlength=len(g.counts))
        incoming[0] += len(x)
        np.testing.assert_allclose(incoming - outgoing, g.counts, atol=2e-12)
        np.testing.assert_allclose(np.bincount(g.event, weights=flows), x.sum(axis=0), atol=2e-12)
        assert flows.sum() == pytest.approx(x.sum())


def test_mean_is_over_all_draws_not_only_selected_and_not_mean_parameters():
    p, x = animation_data(n=3, draws=7)
    g = graph_for(p, x)
    selected = [0, 1]
    result = f.collect_flow_samples(p.samples, selected, g, batch_size=3)
    exact = np.array([graph_for(p, x, k).flow for k in range(14)])
    np.testing.assert_allclose(result.mean_flows, exact[:, result.relevant_ids].mean(axis=0), atol=2e-13)
    assert result.mean_draw_count == 14
    assert np.max(np.abs(result.mean_flows - exact[selected][:, result.relevant_ids].mean(axis=0))) > 0.01
    v = p.samples.mean(axis=(0, 1))
    wrong = dMHN(v[:-1].reshape(4, 3), v[-1], p.events).hypercube_flows(x)
    assert np.max(np.abs(result.mean_flows - wrong.flow[result.relevant_ids])) > 0.01
    np.testing.assert_allclose(result.selected_flows, exact[selected][:, result.relevant_ids], atol=2e-13)
    assert result.source_samples_sha256 == hashlib.sha256(p.samples.astype("<f8").tobytes()).hexdigest()


def test_full_mean_is_computed_before_tour_and_log_ties_use_canonical_edge_order():
    p, _x, plan = plan_for(n=1)
    assert plan.flows.mean_draw_count == np.prod(p.samples.shape[:2])
    assert plan.painter_order.tolist() == [0]
    assert plan.tour_report["largest_jump"] < 1e-13


def test_log_domain_tiny_edges_are_not_removed_by_underflow():
    p, x = animation_data(n=3, draws=3, chains=1)
    p.samples[0, :, 0] = [-900.0, 900.0, -750.0]
    p.samples[0, :, -1] = [800.0, -800.0, 0.0]
    g = graph_for(p, x)
    logs = f.log_flow_batch(p.samples[0], g)
    assert np.isfinite(logs[:, g.relevant]).all()
    assert np.any(np.exp(logs[:, g.relevant]) == 0)
    np.testing.assert_allclose(np.exp(logs).sum(axis=1), x.sum(), rtol=2e-12)
    for k in range(3):
        np.testing.assert_allclose(np.exp(logs[k]), graph_for(p, x, k).flow, rtol=2e-12, atol=2e-12)
    features = f.hellinger_features(np.array([[0.0, -800.0, -np.inf]]), 1)
    assert features[0, 1] > 0  # take square roots BEFORE exponentiation
    assert features[0, 2] == 0


def test_support_and_layout_vertices_depend_on_empirical_endpoints_not_sample():
    p, _ = animation_data(n=4)
    x = np.array([[1, 0, 0, 0]] * 9 + [[1, 1, 0, 0]] * 4 + [[0, 0, 1, 0]] * 7)
    plan = a._prepare_plan(p.samples, p.events, x, 5, np.random.default_rng(1))
    g = plan.flows.graph
    assert len(plan.flows.relevant_ids) == 5
    assert not np.any(g.event[plan.flows.relevant_ids] == 3)
    assert np.isfinite(plan.flows.selected_log_flows).all()


@pytest.mark.parametrize("batch", [1, 2, 5, 512])
def test_mean_and_selected_values_independent_of_batch_partition(batch):
    p, x = animation_data()
    g = graph_for(p, x)
    baseline = f.collect_flow_samples(p.samples, [10, 0, 5], g, batch_size=4)
    got = f.collect_flow_samples(p.samples, [10, 0, 5], g, batch_size=batch)
    np.testing.assert_allclose(got.selected_log_flows, baseline.selected_log_flows, atol=1e-13)
    np.testing.assert_allclose(got.mean_log_flows, baseline.mean_log_flows, atol=1e-13)
    assert got.source_samples_sha256 == baseline.source_samples_sha256


def test_hellinger_features_have_the_requested_distance_not_euclidean_flow_distance():
    probabilities = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.5, 0.0], [0.2, 0.3, 0.5]])
    with np.errstate(divide="ignore"):
        features = f.hellinger_features(np.log(probabilities * 123), 123)
    distances = squareform(pdist(features))
    for i, j in itertools.product(range(len(features)), repeat=2):
        expected = np.linalg.norm(np.sqrt(probabilities[i]) - np.sqrt(probabilities[j])) / np.sqrt(2)
        assert distances[i, j] == pytest.approx(expected, abs=1e-15)
    assert distances[0, 1] == pytest.approx(1)
    assert distances[0, 2] != pytest.approx(np.linalg.norm(probabilities[0] - probabilities[2]))
    assert distances.min() == 0 and distances.max() <= 1 + 1e-15


def test_hellinger_invariant_to_replication_of_empirical_cohort():
    p, x = animation_data()
    g = graph_for(p, x)
    l = f.log_flow_batch(p.samples[0], g)
    a1 = f.hellinger_features(l[:, g.relevant], int(x.sum()))
    a2 = f.hellinger_features(l[:, g.relevant] + np.log(11), int(x.sum()) * 11)
    np.testing.assert_allclose(pdist(a1), pdist(a2), atol=1e-15)


def test_tour_is_a_permutation_closes_in_hellinger_and_does_not_worsen_cycle():
    _p, _x, plan = plan_for(frames=9)
    features = f.hellinger_features(plan.flows.selected_log_flows, plan.flows.total_transitions)
    distances = squareform(pdist(features))
    order = plan.tour_order
    assert set(order) == set(range(9))
    assert plan.tour_report["tour_cycle_length"] <= plan.tour_report["original_cycle_length"] + 1e-12
    np.testing.assert_allclose(plan.tour_report["edge_lengths"], distances[order, np.roll(order, -1)], atol=1e-15)
    assert plan.tour_report["closing_jump"] == pytest.approx(distances[order[-1], order[0]])
    for i in range(7):
        for j in range(i + 2, 9):
            alt = order.copy()
            alt[i + 1 : j + 1] = alt[i + 1 : j + 1][::-1]
            assert distances[alt, np.roll(alt, -1)].sum() >= plan.tour_report["tour_cycle_length"] - 1e-10


def test_shared_geometry_palette_counts_and_painter_order_only_widths_change():
    _, _, plan = plan_for(n=3)
    canvas = a._FixedHypercubeCanvas(plan, **options())
    g = plan.flows.graph
    expected_ids = plan.flows.relevant_ids[np.argsort(plan.flows.mean_log_flows, kind="stable")]
    np.testing.assert_array_equal(canvas.edge_ids, expected_ids)
    lines = canvas.line_collection
    segments, colors = np.array(lines.get_segments()), lines.get_colors().copy()
    box = tuple(canvas.axes.get_position().bounds)
    xy = canvas.axes.mhn_hypercube.coordinates.copy()
    P = canvas.axes.mhn_hypercube.projection
    np.testing.assert_allclose(P @ P.T, np.eye(2), atol=1e-13)
    np.testing.assert_allclose(xy[g.target] - xy[g.source], P[:, g.event].T, atol=1e-13)
    counts = [
        t.get_text()
        for t in canvas.figure.findobj()
        if hasattr(t, "get_text") and str(t.get_gid()).startswith("mhn-flow-count-")
    ]
    assert counts == [str(int(c)) for c in g.counts if c]
    assert canvas.figure._suptitle is None and canvas.axes.get_title() == ""
    assert not canvas.axes.texts
    original_widths = None
    varied = False
    for k in plan.tour_order:
        pixels = canvas.draw_sample(k)
        np.testing.assert_array_equal(lines.get_segments(), segments)
        np.testing.assert_array_equal(lines.get_colors(), colors)
        np.testing.assert_array_equal(canvas.axes.mhn_hypercube.coordinates, xy)
        assert tuple(canvas.axes.get_position().bounds) == box
        assert list(pixels.shape[:2][::-1]) == canvas.pixel_size
        widths = lines.get_linewidths()
        np.testing.assert_allclose(widths, 0.12 * plan.flows.selected_flows[k, plan.painter_order])
        varied |= original_widths is not None and not np.allclose(original_widths, widths)
        original_widths = np.array(widths)
    assert varied
    assert canvas.axes.get_legend().get_window_extent().x0 > canvas.axes.get_window_extent().x1
    assert (
        not canvas.figure.get_layout_engine()
        or canvas.figure.get_layout_engine().__class__.__name__ == "PlaceHolderLayoutEngine"
    )
    canvas.close()


def test_fixed_painter_order_is_not_resorted_when_sample_width_ranking_changes():
    _, _, plan = plan_for(n=4)
    canvas = a._FixedHypercubeCanvas(plan, **options())
    differences = []
    for k in range(len(plan.selected_indices)):
        canvas.draw_sample(k)
        widths = np.array(canvas.line_collection.get_linewidths())
        differences.append(np.any(np.diff(widths) < -1e-5))
    assert any(differences)  # sorted by means, never current-frame widths
    canvas.close()


def test_layout_uses_data_not_posterior_and_does_not_reoptimize_each_frame():
    p, x, plan = plan_for(n=3)
    c1 = a._FixedHypercubeCanvas(plan, **options())
    p.samples *= 2
    plan2 = a._prepare_plan(p.samples, p.events, x, 6, np.random.default_rng(9))
    c2 = a._FixedHypercubeCanvas(plan2, **options())
    np.testing.assert_array_equal(c1.axes.mhn_hypercube.projection, c2.axes.mhn_hypercube.projection)
    np.testing.assert_array_equal(c1.axes.mhn_hypercube.event_vertex_weights, x.sum(axis=0))
    for k in range(2):
        c1.draw_sample(k)
    c1.close()
    c2.close()


def test_canvas_failure_closes_figure(monkeypatch, tmp_path):
    _, _, plan = plan_for()
    before = set(plt.get_fignums())

    def fail(*args, **kwargs):
        raise RuntimeError("test")

    monkeypatch.setattr(a._FixedHypercubeCanvas, "draw_sample", fail)
    with pytest.raises(RuntimeError):
        a._write_gif(tmp_path / "injected_failure.gif", plan, [100] * 6, options())
    assert set(plt.get_fignums()) == before


def test_gif_frame_provenance_timing_palette_and_loop(tmp_path):
    p, x = animation_data(n=2)
    path = tmp_path / "flows.gif"
    report = p.animate_hypercube(x, path, fps=4, duration=2, dpi=60, random_state=42, layout_seed=5)
    assert report["n_frames"] == 8 and report["edge_mean_draw_count"] == 24
    assert report["min_flow"] == 0 and not report["cutoff_used"]
    assert report["layout"]["layout_fixed_across_frames"]
    assert report["layout"]["individual_vertices_moved"] is False
    assert report["layout"]["event_balance_source"] == "empirical_vertex_counts"
    rng = np.random.default_rng(42)
    selected = rng.choice(24, 8, replace=False)
    np.testing.assert_array_equal(report["selected_flat_indices"], selected)
    ordered_indices = selected[report["tour_order"]]
    np.testing.assert_array_equal(report["frame_flat_indices"], ordered_indices)
    np.testing.assert_array_equal(report["frame_chain_indices"], ordered_indices // 12)
    np.testing.assert_array_equal(report["frame_draw_indices"], ordered_indices % 12)
    canonical = report["displayed_edge_ids"]
    independent = np.array([np.log(graph_for(p, x, int(k)).flow[canonical]) for k in ordered_indices])
    # Different arithmetic order is permitted only within floating-point accuracy.
    plan = a._prepare_plan(p.samples, p.events, x, 8, np.random.default_rng(42))
    np.testing.assert_allclose(independent, plan.flows.selected_log_flows[plan.tour_order], atol=1e-12)
    with Image.open(path) as im:
        assert im.n_frames == 8 and im.info["loop"] == 0
        encoded = []
        for k in range(8):
            im.seek(k)
            assert list(im.size) == report["pixel_size"]
            encoded.append(im.info["duration"])
        assert encoded == report["frame_delays_ms"] == [250] * 8
    assert report["encoded_duration_seconds"] == 2
    assert report["gif_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert json.loads(path.with_suffix(".meta.json").read_text()) == report


def test_identical_states_preserved_as_individual_gif_frames(tmp_path):
    p, x = animation_data(n=2, draws=160)
    p.samples[:] = p.samples[0, 0]
    with pytest.warns(UserWarning, match="identical conditional edge flows"):
        r = p.animate_hypercube(x, tmp_path / "repeat.gif", dpi=24)
    assert len(set(r["frame_flat_indices"])) == 300
    with Image.open(tmp_path / "repeat.gif") as im:
        assert im.n_frames == 300
        first = np.array(im.convert("RGB"))
        durations = []
        for k in range(300):
            im.seek(k)
            durations.append(im.info["duration"])
            np.testing.assert_array_equal(im.convert("RGB"), first)
        assert sum(durations) == 10000
        assert durations.count(30) == 200 and durations.count(40) == 100


def test_complete_api_is_reproducible_and_leaves_data_samples_metadata_global_rng_unchanged(tmp_path):
    p, x = animation_data(n=2)
    before, data_before = copy.deepcopy(p), x.copy()
    np.random.seed(142)
    old_rng = copy.deepcopy(np.random.get_state())
    r1 = p.animate_hypercube(x, tmp_path / "a.gif", fps=3, duration=2, dpi=48, random_state=11, layout_seed=8)
    r2 = p.animate_hypercube(x, tmp_path / "b.gif", fps=3, duration=2, dpi=48, random_state=11, layout_seed=8)
    np.testing.assert_array_equal(x, data_before)
    np.testing.assert_array_equal(p.samples, before.samples)
    np.testing.assert_array_equal(p.log_posterior, before.log_posterior)
    assert p.metadata == before.metadata and p.events == before.events
    assert old_rng[0] == np.random.get_state()[0]
    np.testing.assert_array_equal(old_rng[1], np.random.get_state()[1])
    assert old_rng[2:] == np.random.get_state()[2:]
    assert (tmp_path / "a.gif").read_bytes() == (tmp_path / "b.gif").read_bytes()
    assert r1["tour"] == r2["tour"] and r1["layout"] == r2["layout"]
    assert not plt.get_fignums()


def test_no_cutoff_argument_and_all_relevant_edges_include_flows_below_one(tmp_path):
    p, x = animation_data(n=3)
    x = x[:1].tolist() + [[1, 1, 1]]
    r = p.animate_hypercube(x, tmp_path / "all.gif", fps=2, duration=1, dpi=36)
    assert len(r["displayed_edge_ids"]) == 12
    assert np.min(r["posterior_mean_edge_flows"]) < 1
    with pytest.raises(TypeError, match="min_flow"):
        p.animate_hypercube(x, tmp_path / "bad.gif", min_flow=0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fps": 0},
        {"fps": 101},
        {"duration": 0},
        {"duration": False},
        {"fps": 1, "duration": 0.2},
        {"dpi": 0},
        {"dpi": np.nan},
        {"random_state": -1},
        {"layout_seed": False},
        {"label_size": 0},
        {"vertex_scale": -1},
        {"edge_scale": np.inf},
        {"figsize": [5]},
        {"figsize": [0, 1]},
        {"figsize": [500, 500]},
        {"overwrite": 1},
        {"show_progress": "yes"},
    ],
)
def test_invalid_options_rejected_without_output(tmp_path, kwargs):
    p, x = animation_data()
    with pytest.raises(ValueError):
        p.animate_hypercube(x, tmp_path / "bad.gif", **({"fps": 2, "duration": 1} | kwargs))
    assert not list(tmp_path.iterdir())


def test_invalid_inputs_and_missing_base_parameter(tmp_path):
    p, x = animation_data()
    with pytest.raises(ValueError, match="only 24"):
        p.animate_hypercube(x, tmp_path / "insufficient.gif")
    with pytest.raises(ValueError, match="Only GIF"):
        p.animate_hypercube(x, tmp_path / "bad.mp4")
    with pytest.raises(ValueError, match="wild type"):
        p.animate_hypercube(np.zeros_like(x), tmp_path / "wild.gif", fps=2, duration=1)
    with pytest.raises(ValueError, match="Mutation entries"):
        p.animate_hypercube(x.astype(float) + 0.5, tmp_path / "bad.gif", fps=2, duration=1)
    p.samples = p.samples[:, :, :-1]
    with pytest.raises(ValueError, match="log_delta0"):
        p.animate_hypercube(x, tmp_path / "missing.gif", fps=2, duration=1)
    p, x = animation_data()
    p.samples[-1, -1, -1] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        p.animate_hypercube(x, tmp_path / "nan.gif", fps=2, duration=1)
    assert not list(tmp_path.iterdir())


def test_patient_column_names_must_match_not_silently_reordered(tmp_path):
    import pandas as pd

    p, x = animation_data()
    df = pd.DataFrame(x, columns=p.events[::-1])
    with pytest.raises(ValueError, match="names/order"):
        p.animate_hypercube(df, tmp_path / "bad.gif", fps=2, duration=1)


def test_existing_outputs_protected_and_render_failure_leaves_existing_pair(tmp_path, monkeypatch):
    p, x = animation_data(n=2)
    gif, meta = tmp_path / "old.gif", tmp_path / "old.meta.json"
    gif.write_bytes(b"old gif")
    meta.write_bytes(b"old meta")
    with pytest.raises(FileExistsError):
        p.animate_hypercube(x, gif, fps=2, duration=1)

    def fail(path, *args, **kwargs):
        Path(path).write_bytes(b"partial new frame")
        raise RuntimeError("test failed render")

    monkeypatch.setattr(a, "_write_gif", fail)
    with pytest.raises(RuntimeError):
        p.animate_hypercube(x, gif, fps=2, duration=1, overwrite=True)
    assert gif.read_bytes() == b"old gif" and meta.read_bytes() == b"old meta"
    assert set(tmp_path.iterdir()) == {gif, meta}


def test_failed_second_commit_rolls_back_first_output(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    s1, s2 = work / "new.gif", work / "new.json"
    s1.write_bytes(b"new")
    s2.write_bytes(b"new meta")
    d1, d2 = tmp_path / "plot.gif", tmp_path / "plot.json"
    d1.write_bytes(b"old")
    d2.write_bytes(b"old meta")
    real_replace = animation.os.replace

    def fail_second(src, dst):
        if Path(src) == s2:
            raise OSError("failed second commit")
        real_replace(src, dst)

    monkeypatch.setattr(animation.os, "replace", fail_second)
    with pytest.raises(OSError):
        animation._commit_outputs([(s1, d1), (s2, d2)], True, work)
    assert d1.read_bytes() == b"old" and d2.read_bytes() == b"old meta"


def test_actual_cli_loads_data_and_saved_layout_and_protects_inputs(tmp_path, capsys):
    import pandas as pd

    p, x = animation_data(n=2)
    posterior = tmp_path / "posterior.npz"
    p.save(posterior)
    data = tmp_path / "data.csv"
    pd.DataFrame(x, columns=p.events).to_csv(data, index=False)
    layout = tmp_path / "template.meta.json"
    projection = np.array([[-1, 1], [-1, -1]]) / np.sqrt(2)
    layout.write_text(json.dumps({"events": p.events, "projection": projection.tolist()}))
    output = tmp_path / "loop.gif"
    argv = [
        str(posterior),
        str(data),
        "--output",
        str(output),
        "--fps",
        "3",
        "--duration",
        "1",
        "--seed",
        "42",
        "--layout-seed",
        "42",
        "--dpi",
        "48",
        "--layout-from",
        str(layout),
    ]
    assert a.main(argv) == 0
    r = json.loads(output.with_suffix(".meta.json").read_text())
    np.testing.assert_allclose(r["layout"]["projection"], projection, atol=1e-15)
    assert r["layout"]["projection_source"] == "supplied"
    assert "Rendering frames" in capsys.readouterr().out
    original = posterior.read_bytes()
    with pytest.raises(SystemExit) as exc:
        a.main([str(posterior), str(data), "--output", str(posterior), "--overwrite"])
    assert exc.value.code == 2
    assert posterior.read_bytes() == original


def test_resources_are_bounded_not_silently_pruned(monkeypatch):
    p, x = animation_data(n=3)
    g = graph_for(p, x)
    monkeypatch.setattr(f, "_MAX_SELECTED_BYTES", 1)
    with pytest.raises(ValueError, match="no edges"):
        f.collect_flow_samples(p.samples, [0, 1], g)


def test_bad_batches_and_normalizers():
    p, x = animation_data(n=2)
    g = graph_for(p, x)
    with pytest.raises(ValueError):
        f.log_flow_batch(np.zeros((1, 3)), g)
    with pytest.raises(ValueError):
        f.collect_flow_samples(p.samples, [0, 0], g)
    with pytest.raises(ValueError):
        f.collect_flow_samples(p.samples, [-1, 2], g)
    with pytest.raises(ValueError):
        f.collect_flow_samples(p.samples, [0, 1], g, batch_size=False)
    with pytest.raises(ValueError):
        f.hellinger_features(np.array([[0.0]]), 0)
    with pytest.raises(ValueError):
        f.hellinger_features(np.array([[0.0]]), 100)


def test_fixed_palette_preserves_pure_white_black_and_event_swatches():
    from mhn.hypercube import _event_palette

    colors = _event_palette(["A", "B", "C"])
    palette = a._fixed_palette(colors)
    entries = np.array(palette.getpalette(), dtype=np.uint8).reshape(256, 3)
    raw = np.array([[[255, 255, 255], [0, 0, 0]], [[31, 119, 180], [44, 160, 44]]], dtype=np.uint8)
    lut = a._rgb_palette_lookup(bytes(palette.getpalette()))
    frame = a._quantize_rgb(raw, bytes(palette.getpalette()), lut)
    np.testing.assert_array_equal(frame.convert("RGB"), raw)
    assert lut.nbytes == 16 * 1024**2 and not lut.flags.writeable
    for r, g, b in np.rint(colors[:, :3] * 255).astype(int):
        assert tuple(entries[lut[(r << 16) + (g << 8) + b]]) == (r, g, b)
    frame.close()
    palette.close()


def test_encoded_pixels_equal_their_single_draw_render_not_interpolation(tmp_path):
    p, x = animation_data(n=2)
    p.animate_hypercube(x, tmp_path / "loop.gif", fps=2, duration=2, dpi=60, random_state=8, layout_seed=42)
    plan = a._prepare_plan(p.samples, p.events, x, 4, np.random.default_rng(8))
    canvas = a._FixedHypercubeCanvas(plan, **options(dpi=60))
    palette = a._fixed_palette(canvas.palette_colors)
    pal = bytes(palette.getpalette())
    lut = a._rgb_palette_lookup(pal)
    with Image.open(tmp_path / "loop.gif") as gif:
        for k, idx in enumerate(plan.tour_order):
            rgb = canvas.draw_sample(idx)
            reference = a._quantize_rgb(rgb, pal, lut)
            gif.seek(k)
            np.testing.assert_array_equal(reference.convert("RGB"), gif.convert("RGB"))
            assert gif.convert("RGB").getpixel((0, 0)) == (255, 255, 255)
            reference.close()
    palette.close()
    canvas.close()


def test_single_global_gif_palette_is_used_on_every_frame(tmp_path, monkeypatch):
    p, x = animation_data(n=2)
    headers = []
    frames = []
    original_header = GifImagePlugin.getheader
    original_data = GifImagePlugin.getdata

    def header(im, *args, **kwargs):
        headers.append(im.getpalette())
        return original_header(im, *args, **kwargs)

    def data(im, *args, **kwargs):
        frames.append((im.getpalette(), dict(kwargs)))
        return original_data(im, *args, **kwargs)

    monkeypatch.setattr(GifImagePlugin, "getheader", header)
    monkeypatch.setattr(GifImagePlugin, "getdata", data)
    p.animate_hypercube(x, tmp_path / "palette.gif", fps=4, duration=1, dpi=24)
    assert len(headers) == 1 and len(frames) == 4
    assert all(palette == headers[0] for palette, _ in frames)
    assert all(params["include_color_table"] is False and params["disposal"] == 1 for _, params in frames)


def test_crossing_painter_order_stays_fixed_when_widths_swap():
    _, _, plan = plan_for(n=4)
    canvas = a._FixedHypercubeCanvas(plan, **options(dpi=100))
    lines = canvas.line_collection
    seg = np.array(lines.get_segments())
    colors = lines.get_colors()
    crossing = None
    for j in range(len(seg)):
        for k in range(j + 1, len(seg)):
            if np.allclose(colors[j], colors[k]):
                continue
            p1, p2 = seg[j]
            q1, q2 = seg[k]
            mat = np.column_stack((p2 - p1, -(q2 - q1)))
            if abs(np.linalg.det(mat)) < 1e-9:
                continue
            t, u = np.linalg.solve(mat, q1 - p1)
            if 0.15 < t < 0.85 and 0.15 < u < 0.85:
                crossing = (j, k, p1 + t * (p2 - p1))
                break
        if crossing:
            break
    assert crossing is not None
    j, k, point = crossing
    for artist in canvas.axes.get_children():
        if artist is not lines and artist.get_gid() and artist.get_gid().startswith("mhn-flow"):
            artist.set_visible(False)
    lines.set_segments(seg[[j, k]])
    lines.set_color(colors[[j, k]])
    for widths in [[8, 16], [16, 8]]:
        lines.set_linewidth(widths)
        canvas.figure.canvas.draw()
        rgb = np.asarray(canvas.figure.canvas.buffer_rgba())
        x, y = np.rint(canvas.axes.transData.transform(point)).astype(int)
        pixel = rgb[rgb.shape[0] - 1 - y, x, :3]
        np.testing.assert_allclose(pixel, np.rint(255 * colors[k, :3]), atol=2)
    canvas.close()
