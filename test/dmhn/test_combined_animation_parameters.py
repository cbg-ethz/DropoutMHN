import json

import numpy as np
import pytest
from PIL import Image

from mhn.dmhn import combined_animation_parameters as cap
from mhn.dmhn.animation import _tour
from mhn.dmhn.hypercube_animation import _prepare_plan

from ._fixtures import animation_data


def test_combined_parameter_order_uses_parameter_tour(tmp_path):
    p, data = animation_data(n=3)
    path = tmp_path / "combined-params.gif"
    report = cap.animate_combined_by_parameters(
        p, data, path, fps=2, duration=3, random_state=7, parameter_dpi=60, hypercube_dpi=60, overwrite=True
    )
    rng = np.random.default_rng(7)
    plan = _prepare_plan(p.samples, p.events, data, 6, rng)
    order, _stats = _tour(np.asarray(plan.selected_parameters, dtype=float), rng)
    expected_indices = plan.selected_indices[order].tolist()
    assert report["format"] == "dMHN-posterior-combined-animation-parameters"
    assert report["frame_flat_indices"] == expected_indices
    assert report["frame_order_source"].startswith("parameter Euclidean tour")
    assert path.exists() and path.with_suffix(".meta.json").exists()
    with Image.open(path) as gif:
        assert gif.n_frames == report["n_frames"]
        assert gif.size == tuple(report["pixel_size"])
    saved = json.loads(path.with_suffix(".meta.json").read_text())
    assert saved["selected_parameters_sha256"] == report["selected_parameters_sha256"]


def test_posterior_method_delegates_and_keeps_inputs_unchanged(tmp_path):
    p, data = animation_data(n=2)
    before_samples = p.samples.copy()
    before_data = data.copy()
    out = tmp_path / "method.gif"
    report = p.animate_combined_by_parameters(
        data,
        out,
        fps=2,
        duration=2,
        random_state=1,
        parameter_dpi=50,
        hypercube_dpi=50,
        overwrite=True,
        gap_pixels=10,
        matrix_scale=0.4,
    )
    assert report["n_frames"] == 4
    assert report["gap_pixels"] == 10
    assert report["matrix_scale"] == pytest.approx(0.4)
    np.testing.assert_array_equal(p.samples, before_samples)
    np.testing.assert_array_equal(data, before_data)
