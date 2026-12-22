import json

import numpy as np
from PIL import Image

from mhn.dmhn import combined_animation as c
from mhn.dmhn import hypercube_animation as h

from ._fixtures import animation_data


def test_combined_animation_uses_hypercube_tour_and_records_panel_sizes(tmp_path):
    p, data = animation_data(n=3)
    path = tmp_path / "combined.gif"
    report = c.animate_combined(
        p, data, path, fps=2, duration=3, random_state=7, parameter_dpi=60, hypercube_dpi=60, overwrite=True
    )
    plan = h._prepare_plan(p.samples, p.events, data, 6, np.random.default_rng(7))
    expected_indices = plan.selected_indices[plan.tour_order].tolist()
    assert report["format"] == "dMHN-posterior-combined-animation"
    assert report["frame_flat_indices"] == expected_indices
    assert report["frame_order_source"].startswith("hypercube Hellinger tour")
    assert (
        report["parameter_panel_pixel_size"][0] + report["gap_pixels"] + report["hypercube_panel_pixel_size"][0]
        == report["pixel_size"][0]
    )
    assert report["pixel_size"][1] == max(
        report["parameter_panel_pixel_size"][1], report["hypercube_panel_pixel_size"][1]
    )
    assert report["parameter_panel"]["dpi"] == 60
    assert report["hypercube_panel"]["layout_fixed_across_frames"] is True
    assert path.exists() and path.with_suffix(".meta.json").exists()
    with Image.open(path) as gif:
        assert gif.size == tuple(report["pixel_size"])
        assert gif.n_frames == report["n_frames"]
    saved = json.loads(path.with_suffix(".meta.json").read_text())
    assert saved["gif_sha256"] == report["gif_sha256"]
    assert saved["selected_parameters_sha256"] == report["selected_parameters_sha256"]


def test_posterior_method_delegates_and_leaves_inputs_untouched(tmp_path):
    p, data = animation_data(n=2)
    before_samples = p.samples.copy()
    before_data = data.copy()
    out = tmp_path / "method.gif"
    report = p.animate_combined(
        data,
        out,
        fps=2,
        duration=2,
        random_state=1,
        parameter_dpi=50,
        hypercube_dpi=50,
        overwrite=True,
        gap_pixels=10,
    )
    assert report["n_frames"] == 4
    np.testing.assert_array_equal(p.samples, before_samples)
    np.testing.assert_array_equal(data, before_data)
    assert report["gap_pixels"] == 10
