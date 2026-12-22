import matplotlib.pyplot as plt
import numpy as np

from mhn.dmhn import Posterior, dMHN


def test_matrix_tree_and_empty_genotype(tmp_path):
    m = dMHN(np.zeros((4, 3)), -1, ["A", "B", "C"])
    images = m.plot(logarithmic=False)
    fig = images[0].axes.figure
    axes = [image.axes for image in images[:2]]
    assert "Dropout" in [t.get_text() for t in axes[0].get_yticklabels()]
    assert any(t.get_text() == "0.37" for t in axes[0].texts)
    fig.savefig(tmp_path / "matrix.png")
    ax = m.plot_order_tree(
        states=[[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 1, 1]], min_number_of_occurrence=1
    )
    fig = ax.figure
    fig.savefig(tmp_path / "tree.png")
    ax = m.plot_order_tree(states=[[0, 0, 0], [0, 0, 0]], min_number_of_occurrence=1)
    fig = ax.figure
    fig.savefig(tmp_path / "empty_tree.png")
    plt.close("all")


def test_posterior_plots(tmp_path):
    samples = np.random.default_rng(1).normal(0, 0.2, size=(2, 20, 7))
    p = Posterior(samples, np.zeros((2, 20)), ["A", "B"], {})
    funcs = [p.plot_parameter_intervals, p.plot_parameter_dispersion, p.plot_trace, p.plot_dropout_base]
    for k, f in enumerate(funcs):
        fig, _ = f()
        fig.savefig(tmp_path / f"posterior{k}.png")
    assert len(p.order_probabilities([1, 1])) == 2
    assert p.dropout_probabilities(max_draws=4).shape == (4,)
    curves = p.plot_temporal_positions(max_draws=2, trajectories_per_draw=50, bins=5)
    assert set(curves) == {"A", "B"}
    fig, _ax = p.plot_mutation_risks([[0, 0], [0, 1]], "A", max_draws=2)
    fig.savefig(tmp_path / "risk.png")
    plt.close("all")
