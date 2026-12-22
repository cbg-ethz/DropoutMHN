"""Soft vertex-weight balancing and reproducible event-order search."""

import json

import numpy as np
import pandas as pd
import pytest

from mhn._hypercube_layout import (
    _assign,
    balanced_order,
    event_vertex_weights,
    projection_direction,
)
from mhn.hypercube import main
from mhn.model import dMHN


def layout_inputs(n=5, seed=94):
    bits = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(float)
    rng = np.random.default_rng(seed)
    counts = rng.integers(1, 20, len(bits))
    counts *= rng.random(len(bits)) < 0.6
    visible = np.ones(len(bits), dtype=bool)
    radii = np.where(counts > 0, 10.0, 1.0)
    return bits, visible, counts, radii, np.array([570.0, 600.0])


@pytest.mark.parametrize("seed", [0, 42, 1729])
def test_same_seed_same_final_plane_with_different_global_random_state(seed):
    inputs = layout_inputs()
    before = np.random.get_state()
    try:
        np.random.seed(321)
        saved = np.random.get_state()
        a = projection_direction(*inputs, layout_seed=seed)
        after = np.random.get_state()
        np.testing.assert_array_equal(saved[1], after[1])
        assert saved[2:] == after[2:]
        np.random.seed(749)
        b = projection_direction(*inputs, layout_seed=seed)
        np.testing.assert_array_equal(a, b)
    finally:
        np.random.set_state(before)


def test_changing_seed_can_explore_a_different_legal_plane():
    inputs = layout_inputs()
    aa = [projection_direction(*inputs, layout_seed=seed) for seed in [0, 42, 1729]]
    assert any(not np.allclose(aa[0], a, atol=1e-8) for a in aa[1:])
    for a in aa:
        assert a.sum() == pytest.approx(0, abs=1e-13)
        assert a @ a == pytest.approx(1, abs=1e-13)
        assert np.min(np.diff(np.sort(a))) > 1e-10


@pytest.mark.parametrize("seed", [-1, 1.5, "42", None, True, np.nan])
def test_invalid_seed_refused(seed):
    with pytest.raises(ValueError, match="layout_seed"):
        projection_direction(*layout_inputs(3), layout_seed=seed)


def test_soft_order_can_improve_observed_spacing_by_overruling_frequency_rank():
    # This fixture has many observed genotypes. Making frequency rank a hard
    # slope constraint creates near-coincidences in a mutation-count layer.
    bits, visible, counts, radii, available = layout_inputs(8, seed=95)
    a = projection_direction(bits, visible, counts, radii, available, layout_seed=42)
    weight_order = balanced_order(event_vertex_weights(counts, bits))
    assert not np.array_equal(np.argsort(abs(a)), weight_order)
    forced = _assign(a, weight_order)[0]

    def min_observed_gap(plane):
        x = bits @ plane
        layers = bits.sum(axis=1)
        return min(np.diff(np.sort(x[(counts > 0) & (layers == k)])).min(initial=np.inf) for k in range(9))

    # Both use exactly the same set of directions. Changing assignment alone
    # is allowed to improve spacing; this is not per-vertex jitter/stretching.
    np.testing.assert_allclose(np.sort(abs(a)), np.sort(abs(forced)))
    assert min_observed_gap(a) > min_observed_gap(forced) * 2
    p = np.vstack([a, -np.ones(8) / np.sqrt(8)])
    np.testing.assert_allclose(p @ p.T, np.eye(2), atol=2e-14)


def test_priority_is_soft_but_still_counts_only_in_metadata():
    m = dMHN(np.zeros((4, 3)), -1, ["A", "B", "C"])
    data = np.array([[1, 0, 0]] * 9 + [[0, 1, 0]] * 4 + [[0, 1, 1]] * 3)
    a = m.plot_hypercube_flows(data, min_flow=0, layout_seed=42)
    r = a.mhn_hypercube.report()
    assert r["layout_seed"] == 42
    assert r["frequency_order_is_constraint"] is False
    assert r["event_vertex_weights"] == [9, 7, 3]
    assert r["empirical_event_priority"] == ["A", "B", "C"]
    assert r["projection_source"] == "seeded_search"
    assert "spacing first" in r["layout_objective"]
    assert r["plot_event_order"] == [m.events[i] for i in a.mhn_hypercube.plot_event_order]


def test_supplied_projection_bypasses_search_for_all_seeds():
    m = dMHN(np.zeros((5, 4)), -1, ["A", "B", "C", "D"])
    given = np.array([-1.3, -0.4, 0.35, 1.1])
    given -= given.mean()
    given /= np.linalg.norm(given)
    data = np.array([[0, 0, 0, 0], [1, 0, 1, 0], [1, 1, 0, 1]])
    for seed in [0, 42, 1729]:
        a = m.plot_hypercube_flows(data, min_flow=0, vertical_weights=given, layout_seed=seed)
        np.testing.assert_allclose(a.mhn_hypercube.projection[0], given, atol=1e-14)
        assert a.mhn_hypercube.report()["projection_source"] == "supplied"


def test_cli_seed_and_saved_reproducible_projection(tmp_path):
    m = dMHN(np.zeros((4, 3)), -1, ["A", "B", "C"])
    df = pd.DataFrame([[1, 0, 0], [1, 1, 0], [0, 1, 1], [1, 1, 1]], columns=m.events)
    mp, dp = tmp_path / "model.json", tmp_path / "data.csv"
    m.save(mp)
    df.to_csv(dp, index=False)
    files = []
    for suffix in ["first", "repeat"]:
        out = tmp_path / (suffix + ".svg")
        assert main([str(mp), str(dp), "--output", str(out), "--layout-seed", "42", "--min-flow", "0"]) == 0
        files.append(json.loads(out.with_suffix(".meta.json").read_text()))
    assert files[0]["layout_seed"] == files[1]["layout_seed"] == 42
    np.testing.assert_array_equal(files[0]["projection"], files[1]["projection"])
    assert files[0]["numbered_vertex_overlap_count"] == 0


def test_cli_invalid_seed_does_not_write_output(tmp_path):
    m = dMHN(np.zeros((3, 2)), -1, ["A", "B"])
    mp, dp, out = tmp_path / "model.json", tmp_path / "data.csv", tmp_path / "bad.svg"
    m.save(mp)
    pd.DataFrame([[1, 0], [1, 1]], columns=m.events).to_csv(dp, index=False)
    with pytest.raises(SystemExit):
        main([str(mp), str(dp), "--output", str(out), "--layout-seed", "-1"])
    assert not out.exists()
