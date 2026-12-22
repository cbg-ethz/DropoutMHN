"""Independent checks of flows, geometry, labels, and the no-refitting CLI."""

import itertools
import json
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from mhn.hypercube import compute_hypercube_flows, main, plot_hypercube_flows
from mhn.model import cMHN, dMHN, oMHN


def build(kind, n=3, seed=125):
    rng = np.random.default_rng(seed)
    theta = rng.normal(0, 0.7, (n, n))
    terminal = rng.normal(0, 0.9, n)
    events = [f"Mutation_{i + 1}" for i in range(n)]
    if kind == "c":
        return cMHN(theta, events=events)
    if kind == "o":
        return oMHN(np.vstack([theta, terminal]), events=events)
    return dMHN(np.vstack([theta, terminal]), -0.6, events=events)


def make_data(n=3):
    bits = (np.arange(1 << n)[:, None] >> np.arange(n)) & 1
    return np.repeat(bits, 1 + np.arange(1 << n) % 3, axis=0).astype(np.int32)


def independent_rates(model):
    n = model.log_theta.shape[1]
    size = 1 << n
    rates, obs, drop = np.zeros((size, n)), np.ones(size), np.zeros(size)
    for s in range(size):
        for i in range(n):
            if not s & (1 << i):
                rates[s, i] = np.exp(model.log_theta[i, i])
                for j in range(n):
                    if s & (1 << j):
                        rates[s, i] *= np.exp(model.log_theta[i, j])
        if isinstance(model, oMHN):
            for j in range(n):
                if s & (1 << j):
                    obs[s] *= np.exp(model.log_theta[n, j])
        if isinstance(model, dMHN):
            drop[s] = np.exp(model.log_delta0)
            for j in range(n):
                if s & (1 << j):
                    drop[s] *= np.exp(model.log_theta[n, j])
    return rates, obs, drop


def enumerate_histories(model, graph):
    rates, obs, drop = independent_rates(model)
    exits = rates.sum(axis=1) + obs + drop
    lookup = {(int(s), int(t)): k for k, (s, t) in enumerate(zip(graph.source, graph.target))}
    expected = np.zeros(len(graph.source))
    histories = {}
    for y, c in enumerate(graph.counts):
        if not c:
            continue
        active = [i for i in range(graph.n_events) if y & (1 << i)]
        records = []
        for order in itertools.permutations(active):
            s, p, edges = 0, 1.0, []
            for i in order:
                t = s | (1 << i)
                p *= rates[s, i] / exits[s]
                edges.append(lookup[s, t])
                s = t
            p *= obs[y] / exits[y]
            records.append((edges, p))
        total = sum(p for _, p in records)
        histories[y] = [(edges, p / total) for edges, p in records]
        for edges, p in records:
            expected[edges] += c * p / total
    return expected, histories


@pytest.mark.parametrize("kind", ["c", "o", "d"])
@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_flows_against_complete_path_enumeration(kind, n):
    model = build(kind, n)
    graph = model.hypercube_flows(make_data(n))
    expected, histories = enumerate_histories(model, graph)
    np.testing.assert_allclose(graph.flow, expected, atol=3e-13, rtol=3e-13)
    for threshold in [0.0, 0.5, 1.0, 2.0, 10.0]:
        mask = graph.edge_mask(threshold)
        coverage = (
            sum(
                graph.counts[y] * sum(p for edges, p in history if all(mask[edges]))
                for y, history in histories.items()
            )
            / graph.observed
        )
        assert graph.coverage(threshold)["complete_history_fraction"] == pytest.approx(coverage, abs=3e-13)
    assert graph.coverage(0)["complete_history_fraction"] == pytest.approx(1.0)


@pytest.mark.parametrize("kind", ["c", "o", "d"])
def test_flows_against_dense_forward_adjoint_formula(kind):
    model = build(kind, 4)
    graph = compute_hypercube_flows(model, make_data(4))
    rates, obs, drop = independent_rates(model)
    A = np.diag(rates.sum(axis=1) + obs + drop)
    for s, t, i in zip(graph.source, graph.target, graph.event):
        A[t, s] = -rates[s, i]
    e0 = np.eye(len(graph.counts))[0]
    u = np.linalg.solve(A, e0)
    p_obs = obs * u
    b = graph.counts * obs / p_obs
    h = np.linalg.solve(A.T, b)
    reference = u[graph.source] * rates[graph.source, graph.event] * h[graph.target]
    np.testing.assert_allclose(graph.flow, reference, atol=2e-13, rtol=2e-13)


@pytest.mark.parametrize("kind", ["c", "o", "d"])
def test_node_conservation_and_per_event_totals(kind):
    data = make_data(5)
    graph = build(kind, 5).hypercube_flows(data)
    incoming = np.bincount(graph.target, weights=graph.flow, minlength=len(graph.counts))
    incoming[0] += graph.observed
    outgoing = np.bincount(graph.source, weights=graph.flow, minlength=len(graph.counts))
    np.testing.assert_allclose(incoming, outgoing + graph.counts, atol=5e-12)
    for i in range(5):
        assert graph.flow[graph.event == i].sum() == pytest.approx(data[:, i].sum())
    assert graph.flow.sum() == pytest.approx(data.sum())
    np.testing.assert_allclose(np.exp(graph.log_visits), incoming, atol=5e-12)


def test_internal_observed_node_stops_some_patients_not_every_history():
    model = dMHN(np.zeros((3, 2)), -1, events=["A", "B"])
    data = np.array([[1, 0]] * 20 + [[1, 1]] * 10)
    table = model.hypercube_flows(data).to_frame().set_index(["source", "target"])
    assert table.loc[(0, 1), "expected_patients"] == pytest.approx(25)
    assert table.loc[(1, 3), "expected_patients"] == pytest.approx(5)
    assert table.loc[(0, 2), "expected_patients"] == pytest.approx(5)
    assert table.loc[(2, 3), "expected_patients"] == pytest.approx(5)


def test_structural_filter_only_ancestors_of_observed_endpoints():
    model = build("d", 4)
    x = np.array([[1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]])
    graph = model.hypercube_flows(x)
    expected = ((graph.target & 3) == graph.target) | ((graph.target & 4) == graph.target)
    np.testing.assert_array_equal(graph.relevant, expected)
    assert graph.coverage(0)["drawn_edges"] == 5
    assert graph.flow[graph.event == 3].sum() == 0
    full = model.hypercube_flows(np.ones((1, 4)))
    assert full.relevant.all()


def test_dropout_changes_order_flows_and_base_is_used():
    data = np.ones((20, 2))
    params = np.zeros((3, 2))
    params[-1] = [3, -2]
    a = dMHN(params, -4).hypercube_flows(data)
    b = dMHN(params, 2).hypercube_flows(data)
    assert np.max(np.abs(a.flow - b.flow)) > 1
    # No-droput approximation is not silently substituted.
    no_drop = cMHN(params[:2]).hypercube_flows(data)
    assert np.max(np.abs(no_drop.flow - b.flow)) > 1


def test_observation_effects_equivalent_classical_mhn():
    model = build("o", 4)
    data = make_data(4)
    a = model.hypercube_flows(data)
    b = model.get_equivalent_classical_mhn().hypercube_flows(data)
    np.testing.assert_allclose(a.flow, b.flow, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("kind", ["c", "o", "d"])
def test_model_data_immutable_and_node_area_edge_width_scales(kind):
    model, data = build(kind), make_data()
    matrix_before = model.log_theta.copy()
    data_before = data.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        ax = model.plot_hypercube_flows(data, min_flow=1, vertex_scale=11, edge_scale=0.23)
    info = ax.mhn_hypercube
    collections = {c.get_gid(): c for c in ax.collections}
    observed = [a for a in ax.artists if (a.get_gid() or "").startswith("mhn-flow-observed-")]
    assert len(observed) == int(np.count_nonzero(info.flows.counts > 0))
    assert np.min(info.ellipse_minor[info.flows.counts > 0]) >= 11.0
    np.testing.assert_array_equal(info.ellipse_major, info.ellipse_minor)
    np.testing.assert_allclose(
        collections["mhn-flow-edges"].get_linewidths(), 0.23 * info.flows.flow[info.draw_order]
    )
    np.testing.assert_array_equal(model.log_theta, matrix_before)
    np.testing.assert_array_equal(data, data_before)
    assert ax.get_legend() is not None
    assert ax.figure._suptitle is None
    assert ax.get_title() == ax.get_xlabel() == ax.get_ylabel() == ""
    assert not ax.axison
    present = set(info.flows.event[info.edge_mask].tolist())
    assert not ax.texts
    assert {t.get_text() for t in ax.get_legend().get_texts()} == {model.events[i] for i in present}
    for v in (info.flows.flow, info.coordinates, info.projection):
        assert not v.flags.writeable


@pytest.mark.parametrize("n", [2, 3, 4, 8])
def test_projection_is_orthographic_layered_and_parallel(n):
    model = build("d", n)
    # Observing the fully mutated genotype makes every possible cube edge relevant.
    data = np.ones((100, n))
    ax = model.plot_hypercube_flows(data, min_flow=0)
    info = ax.mhn_hypercube
    P, z, g = info.projection, info.coordinates, info.flows
    np.testing.assert_allclose(P @ P.T, np.eye(2), atol=1e-13)
    np.testing.assert_allclose(
        z[:, 1], np.array([(n / 2 - s.bit_count()) / np.sqrt(n) for s in range(1 << n)]), atol=1e-13
    )
    np.testing.assert_allclose(z[g.target] - z[g.source], P[:, g.event].T, atol=1e-13)
    for k in range(n + 1):
        layer_y = np.sort(z[[s for s in range(1 << n) if s.bit_count() == k], 0])
        if len(layer_y) > 1:
            assert np.diff(layer_y).min() > 1e-10
    assert info.labels == {}
    assert len(ax.get_legend().get_texts()) == n
    # A new call has the same plane; supplied plane reproduces it as well.
    ax2 = model.plot_hypercube_flows(data, min_flow=0, vertical_weights=P[0])
    np.testing.assert_allclose(ax2.mhn_hypercube.coordinates, z, atol=1e-13)


def test_legend_stays_right_after_resize_and_aspect_change(tmp_path):
    model = build("d", 3)
    ax = model.plot_hypercube_flows(make_data(), min_flow=0)
    info = ax.mhn_hypercube
    before = info.coordinates.copy()
    for size in [(12, 8), (8, 12), (15, 4)]:
        ax.figure.set_size_inches(size)
        ax.set_aspect("auto")
        ax.figure.canvas.draw()
        legend = ax.get_legend()
        assert legend.get_window_extent().x0 > ax.get_window_extent().x1
        assert not ax.texts
        np.testing.assert_array_equal(info.coordinates, before)
    with matplotlib.rc_context({"svg.fonttype": "none"}):
        ax.figure.savefig(tmp_path / "colors.svg")
    svg = (tmp_path / "colors.svg").read_text()
    assert svg.count("<text") >= 3
    for label in model.events:
        assert label in svg


@pytest.mark.parametrize("kind", ["c", "o", "d"])
def test_single_mutation_and_all_wild_type(kind):
    model = build(kind, 1)
    x = np.array([[0]] * 3 + [[1]] * 2)
    ax = model.plot_hypercube_flows(x, vertical_weights=[0])
    assert not ax.texts
    assert [t.get_text() for t in ax.get_legend().get_texts()] == model.events
    z = ax.mhn_hypercube.coordinates
    assert z[0, 0] == pytest.approx(z[1, 0])
    assert z[0, 1] > z[1, 1]
    assert ax.mhn_hypercube.flows.flow[0] == pytest.approx(2)
    assert ax.mhn_hypercube.report()["complete_history_fraction"] == pytest.approx(1)
    wild = model.plot_hypercube_flows(np.zeros((8, 1)))
    assert not wild.texts
    assert wild.mhn_hypercube.report()["drawn_edges"] == 0
    assert wild.mhn_hypercube.report()["mutant_complete_history_fraction"] is None
    wild.figure.canvas.draw()


def test_disconnected_endpoints_remain_and_filter_never_changes_weights():
    model, data = build("d"), make_data()
    g = model.hypercube_flows(data)
    before = g.flow.copy()
    with pytest.warns(UserWarning, match="disconnects"):
        ax = g.plot(min_flow=1e6)
    assert not ax.texts
    assert not ax.mhn_hypercube.edge_mask.any()
    assert np.all(ax.mhn_hypercube.vertex_mask[g.counts > 0])
    np.testing.assert_array_equal(g.flow, before)
    r = ax.mhn_hypercube.report()
    assert r["edge_flow_fraction"] == 0
    assert r["complete_history_fraction"] == g.counts[0] / g.observed
    assert r["mutant_complete_history_fraction"] == 0


def test_rare_endpoint_logs_do_not_underflow_to_impossible_data():
    model = dMHN(np.array([[-1000, 0], [0, -1100], [2, -1]]), 1, events=["A", "B"])
    data = np.ones((100, 2))
    assert model.compute_marginal_likelihood(data[0]) == 0
    g = model.hypercube_flows(data)
    assert np.isfinite(g.log_flow).all()
    assert np.isfinite(g.flow).all()
    assert g.flow.sum() == pytest.approx(200)
    assert g.coverage(0)["complete_history_fraction"] == pytest.approx(1)


@pytest.mark.parametrize(
    "bad", [np.array([[1, np.nan, 0]]), np.array([[1, 0.5, 0]]), np.ones((2, 4)), np.ones(3), np.empty((0, 3))]
)
def test_invalid_patient_inputs(bad):
    with pytest.raises(ValueError):
        build("d").hypercube_flows(bad)


def test_dataframe_names_must_align_and_constants_allowed():
    model = build("d")
    x = pd.DataFrame([[1, 1, 0]], columns=model.events)
    assert model.hypercube_flows(x).observed == 1
    with pytest.raises(ValueError, match="names/order"):
        model.hypercube_flows(x[x.columns[::-1]])
    # Unnamed classical model can take names from the dataframe.
    c = cMHN(np.zeros((3, 3)))
    assert c.hypercube_flows(x).events == tuple(x.columns)


@pytest.mark.parametrize(
    "arg,value",
    [
        ("min_flow", -1),
        ("min_flow", np.nan),
        ("edge_scale", 0),
        ("vertex_scale", -1),
        ("label_size", 0),
        ("dot_size", np.inf),
        ("vertical_weights", [1, 1, 1]),
        ("vertical_weights", [1, 2]),
        ("vertical_weights", [np.nan, 2, 3]),
        ("vertical_weights", [1, 1, 2]),
    ],
)
def test_invalid_display_inputs(arg, value):
    with pytest.raises(ValueError):
        build("d").plot_hypercube_flows(make_data(), **{arg: value})


def test_equal_to_threshold_is_retained_up_to_roundoff():
    g = build("d", 1).hypercube_flows(np.ones((5, 1)))
    assert g.edge_mask(5).all()
    assert not g.edge_mask(5.000001).any()


def test_cli_roundtrip_svg_and_overwrite_protection(tmp_path, capsys):
    model = build("d")
    model_path, csv_path, output = tmp_path / "model.json", tmp_path / "data.csv", tmp_path / "flow.svg"
    model.save(model_path)
    pd.DataFrame(make_data(), columns=model.events).to_csv(csv_path, index=False)
    args = [str(model_path), str(csv_path), "--output", str(output), "--min-flow", "0"]
    assert main(args) == 0
    assert output.is_file()
    report = json.loads(output.with_suffix(".meta.json").read_text())
    assert report["complete_history_fraction"] == pytest.approx(1)
    assert report["label_edges"] == {}
    assert report["legend_events"] == model.events
    assert report["orientation"] == "top-to-bottom"
    assert "<text" in output.read_text()
    assert "posterior" not in output.read_text()
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2
    assert main(args + ["--overwrite"]) == 0
    with pytest.raises(SystemExit):
        main(args[:-3] + [str(tmp_path / "bad.pdf")])


def test_method_function_and_precomputed_paths_agree():
    model, data = build("d"), make_data()
    axes = [
        model.plot_hypercube_flows(data, min_flow=0),
        plot_hypercube_flows(model, data, min_flow=0),
        model.hypercube_flows(data).plot(min_flow=0),
    ]
    for ax in axes[1:]:
        np.testing.assert_array_equal(ax.mhn_hypercube.coordinates, axes[0].mhn_hypercube.coordinates)
        np.testing.assert_array_equal(ax.mhn_hypercube.flows.flow, axes[0].mhn_hypercube.flows.flow)


def test_uses_supplied_axes_without_changing_existing_title():
    _fig, ax = plt.subplots()
    ax.set_title("User-added caption")
    result = build("d").plot_hypercube_flows(make_data(), min_flow=0, ax=ax)
    assert result is ax
    assert result.get_title() == "User-added caption"


def test_mutations_outside_observed_endpoint_still_enter_exit_rates():
    theta = np.zeros((4, 3))
    theta[2, 0] = 5.0  # Once A occurs, an unobserved C acquisition is very fast.
    full = dMHN(theta, -1).hypercube_flows(np.array([[1, 1, 0]] * 20))
    restricted = dMHN(np.zeros((3, 2)), -1).hypercube_flows(np.ones((20, 2)))
    full_ab = full.flow[(full.source == 1) & (full.target == 3)][0]
    restricted_ab = restricted.flow[(restricted.source == 1) & (restricted.target == 3)][0]
    assert full_ab < 1
    assert restricted_ab == pytest.approx(10)
    assert not full.relevant[full.event == 2].any()


def test_full_eight_cube_symmetric_closed_form():
    from math import comb

    n, patients = 8, 400
    model = dMHN(np.zeros((n + 1, n)), -0.3)
    graph = model.hypercube_flows(np.ones((patients, n)))
    expected = [patients / (comb(n, int(s).bit_count()) * (n - int(s).bit_count())) for s in graph.source]
    np.testing.assert_allclose(graph.flow, expected, rtol=4e-14)
    assert len(graph.flow) == 1024
    assert graph.flow.sum() == pytest.approx(n * patients)


def test_linear_cohort_scaling_of_flows():
    model, data = build("d"), make_data()
    a = model.hypercube_flows(data)
    b = model.hypercube_flows(np.tile(data, (3, 1)))
    np.testing.assert_allclose(b.flow, 3 * a.flow, rtol=1e-13)
    np.testing.assert_array_equal(b.counts, 3 * a.counts)


def test_legend_uses_literal_mutation_names_not_mathtext(tmp_path):
    events = ["T66.maj", "Q148_$", "G140\\S"]
    model = dMHN(np.zeros((4, 3)), -1, events=events)
    ax = model.plot_hypercube_flows(make_data(), min_flow=0)
    assert not ax.texts
    assert {t.get_text() for t in ax.get_legend().get_texts()} == set(events)
    assert not any(t.get_parse_math() for t in ax.get_legend().get_texts())
    ax.figure.savefig(tmp_path / "names.png")


def test_cli_protects_parameter_csv_metadata(tmp_path):
    model = build("d")
    path, data = tmp_path / "parameters.csv", tmp_path / "data.csv"
    model.save(path)
    pd.DataFrame(make_data(), columns=model.events).to_csv(data, index=False)
    original = path.with_suffix(".meta.json").read_bytes()
    with pytest.raises(SystemExit) as exc:
        main([str(path), str(data), "--output", str(path.with_suffix(".svg")), "--overwrite"])
    assert exc.value.code == 2
    assert path.with_suffix(".meta.json").read_bytes() == original


def test_plot_event_order_balances_heavier_events_toward_the_middle():
    model = dMHN(np.zeros((5, 4)), -1, events=["A", "B", "C", "D"])
    data = np.array([[1, 0, 0, 0]] * 40 + [[1, 1, 0, 0]] * 30 + [[1, 1, 1, 0]] * 20 + [[1, 1, 1, 1]] * 10)
    ax = model.plot_hypercube_flows(data, min_flow=0)
    order = ax.mhn_hypercube.report()["plot_event_order"]
    assert set(order) == set(model.events)
    assert order[:2] == ["A", "B"]


def test_numbered_circles_have_common_text_fitting_diameter():
    model = dMHN(np.zeros((3, 2)), -1, events=["A", "B"])
    data = np.array([[1, 0]] * 3 + [[0, 1]] * 9 + [[1, 1]] * 12)
    ax = model.plot_hypercube_flows(data, min_flow=0, vertex_scale=10, label_size=9)
    info = ax.mhn_hypercube
    assert np.min(info.ellipse_minor[1:]) >= 10
    np.testing.assert_array_equal(info.ellipse_major[1:], info.ellipse_minor[1:])
    np.testing.assert_array_equal(info.ellipse_major[1:], info.ellipse_minor[1:])
