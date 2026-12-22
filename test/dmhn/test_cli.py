"""Command-line defaults, diagnostics and output files."""

import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import plot_dmhn
import run_dmhn
from mhn.dmhn import Posterior
from mhn.dmhn.cli import main
from mhn.dmhn.mcmc import ConvergenceWarning


@pytest.fixture
def inputs(tmp_path):
    x = pd.DataFrame(np.tile([[0, 0], [1, 0], [0, 1], [1, 1]], (8, 1)), columns=["A", "B"])
    csv = tmp_path / "data file.csv"
    x.to_csv(csv, index=False)
    out = tmp_path / "results"
    return [str(csv), "--dropout-count", "10", "--output", str(out), "--lambda", "0.02"], out


def test_workflow_defaults():
    args = run_dmhn.parser().parse_args(["data.csv", "--dropout-count", "10"])
    assert (args.seed, args.chains, args.warmup, args.draws, args.thin) == (42, 4, 10000, 100000, 5)
    assert args.lam is None and args.folds == 5


def test_fit_command(inputs):
    args, out = inputs
    sampling = ["--mala", "--draws", "8", "--warmup", "20", "--thin", "1", "--chains", "2", "--seed", "12"]
    with pytest.warns(ConvergenceWarning):
        assert main(args + sampling) == 0
    for name in ["model.json", "log_parameters.meta.json", "parameters.png", "mutation_orders.png"]:
        assert (out / name).is_file()
    report = json.loads((out / "run_summary.json").read_text())
    assert report["dropout_count"] == 10
    assert report["mala_diagnostics"]["passed"] is False
    assert Posterior.load(out / "posterior.npz").samples.shape == (2, 8, 7)
    with pytest.raises(SystemExit):
        main(args)


def test_workflow_output_and_overrides(inputs, capsys):
    args, out = inputs
    args += ["--seed", "7", "--chains", "2", "--warmup", "30", "--draws", "12", "--thin", "2"]
    args += ["--interval", "0.8", "--fps", "4", "--duration", "1", "--dpi", "60", "--gif-dpi", "48"]
    assert run_dmhn.main(args) == 0
    assert not (out / "cross_validation.csv").exists()
    report = json.loads((out / "run_summary.json").read_text())
    p = Posterior.load(out / "posterior.npz")
    for key, val in {"seed": 7, "chains": 2, "warmup": 30, "draws": 12, "thin": 2}.items():
        assert report[key] == p.metadata[key] == val
    assert report["alpha"] == (32 + 10) * 0.02
    assert report["interval"] == 0.8
    assert report["mala_diagnostics"] == p.check_convergence(warn=False)
    assert report["acceptance_rates"] == [c["acceptance_rate"] for c in p.metadata["chain_info"]]
    pd.testing.assert_frame_equal(pd.read_csv(out / "posterior_summary.csv", index_col=0), p.summary(interval=0.8))
    with Image.open(out / "posterior_hypercube.gif") as gif:
        assert gif.n_frames == 4
    for name in ["parameters.png", "hypercube.png", "posterior_intervals.png"]:
        with Image.open(out / name) as im:
            im.verify()

    output = capsys.readouterr().out
    assert "convergence checks failed" in output
    assert "orthographic" not in output and "annotations" not in output
    plot = ["intervals", str(out / "model.json"), str(out / "posterior.npz")]
    assert plot_dmhn.main(plot + ["--output", str(out / "replot.png"), "--dpi", "50"]) == 0
    assert capsys.readouterr().out.strip() == f"Saved {out / 'replot.png'}"
    with pytest.raises(SystemExit):
        run_dmhn.main(args)


def test_invalid_timing_stops_before_fitting(inputs):
    args, out = inputs
    with pytest.raises(SystemExit):
        run_dmhn.main(args + ["--draws", "1"])
    assert not out.exists()
