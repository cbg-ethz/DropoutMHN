import numpy as np
import pytest

from mhn.dmhn import Posterior, dMHN, dMHNOptimizer
from mhn.dmhn.mcmc import mala_chain, sample_posterior


def test_simulation_and_conditional_doob():
    m = dMHN(np.array([[-0.7, 0.5], [0.2, -0.6], [-0.8, 0.3]]), -0.5)
    sim = m.simulate_cohort(8000, random_state=43)
    assert sim.dropout_count == np.count_nonzero(~sim.observed)
    assert abs(sim.dropout_count / 8000 - m.dropout_probability) < 0.025
    cond = m.simulate_cohort(8000, conditional=True, random_state=12)
    assert cond.dropout_count == 0
    index = cond.genotypes @ np.array([1, 2])
    empirical = np.bincount(index, minlength=4) / 8000
    np.testing.assert_allclose(empirical, m.distribution(), atol=0.025)
    assert np.all(cond.event_times[np.isfinite(cond.event_times)] >= 0)
    assert np.all(np.nan_to_num(cond.event_times) <= cond.terminal_times[:, None])
    for k in range(20):
        assert list(cond.event_times[k, list(cond.orders[k])]) == sorted(cond.event_times[k, list(cond.orders[k])])


def test_artificial_data():
    m = dMHN(np.zeros((3, 2)), 0, ["A", "B"])
    x = m.sample_artificial_data(10000, random_state=5)
    empirical = np.bincount(x @ np.array([1, 2]), minlength=4) / len(x)
    np.testing.assert_allclose(empirical, m.distribution(), atol=0.02)
    assert list(m.sample_artificial_data(2, True, 1).columns) == ["A", "B"]


def test_timed_risk_one_event():
    m = dMHN(np.array([[np.log(2)], [-0.5]]), np.log(0.8))
    t = 0.7
    assert m.mutation_risks([0], t)[0] == pytest.approx(1 - np.exp(-2 * t))
    assert m.mutation_risks([0], t, stop_at_dropout=True)[0] == pytest.approx(2 / 2.8 * (1 - np.exp(-2.8 * t)))
    assert m.mutation_risks([1], t)[0] == pytest.approx(1)
    assert m.mutation_risks([0], 0)[0] == 0


def test_generic_mala_gaussian_and_rejection():
    def target(x):
        return -0.5 * x @ x, -x

    values, _, info = mala_chain(target, np.array([4.0, -5.0]), draws=25000, warmup=0, step_size=1.8, rng=121)
    np.testing.assert_allclose(values.mean(axis=0), 0, atol=0.045)
    np.testing.assert_allclose(values.var(axis=0), 1, atol=0.055)
    assert 0.1 < info["acceptance_rate"] < 0.95
    assert np.any(np.all(np.diff(values, axis=0) == 0, axis=1))


def test_mala_shapes_reproducibility_save_and_cohort_guard(tmp_path):
    data = np.tile([[0], [1]], (20, 1))
    opt = dMHNOptimizer().load_data_matrix(data, 20)
    model = opt.train(lam=0.05)
    kwargs = {"draws": 20, "warmup": 50, "thin": 2, "chains": 2, "seed": 73, "check_diagnostics": False}
    a = opt.sample_posterior(**kwargs)
    b = opt.sample_posterior(**kwargs)
    np.testing.assert_array_equal(a.samples, b.samples)
    assert a.log_theta.shape == (2, 20, 2, 1)
    assert a.log_delta0.shape == (2, 20)
    assert np.all(np.isfinite(a.log_posterior))
    a.save(tmp_path / "posterior.npz")
    loaded = Posterior.load(tmp_path / "posterior.npz")
    np.testing.assert_array_equal(loaded.samples, a.samples)
    assert loaded.events == a.events
    assert len(a.summary(diagnostics=False)) == 3
    with pytest.raises(ValueError, match="differ"):
        sample_posterior(model, data, 21, **kwargs)


def test_mala_warmup_does_not_enter_samples():
    target = lambda x: (-x @ x / 2, -x)
    samples, lp, info = mala_chain(target, np.zeros(1), draws=9, warmup=13, thin=3, rng=1)
    assert samples.shape == (9, 1) and lp.shape == (9,)
    assert info["step_size"] > 0
    assert info["tuning_bound_hits"] == 0


def test_saved_chain_continuation_is_exact(tmp_path):
    import pandas as pd

    from mhn.dmhn import Posterior, dMHNOptimizer

    x = pd.DataFrame(np.tile([[0, 0], [1, 0], [0, 1], [1, 1]], (8, 1)), columns=["A", "B"])
    opt = dMHNOptimizer().load_data_matrix(x, 12)
    opt.train(lam=0.02)
    first = opt.sample_posterior(draws=12, warmup=25, thin=2, chains=2, seed=4, check_diagnostics=False)
    first.save(tmp_path / "chains.npz")
    restored = Posterior.load(tmp_path / "chains.npz")
    resumed = restored.extend(x, 12, draws=8, check_diagnostics=False)
    uninterrupted = opt.sample_posterior(draws=20, warmup=25, thin=2, chains=2, seed=4, check_diagnostics=False)
    np.testing.assert_array_equal(resumed.samples, uninterrupted.samples)
    np.testing.assert_array_equal(resumed.log_posterior, uninterrupted.log_posterior)
    assert resumed.metadata["draws"] == 20
    assert first.samples.shape[1] == 12
    with pytest.raises(ValueError, match="cohort differs"):
        restored.extend(x, 13, draws=1, check_diagnostics=False)
    with pytest.raises(ValueError, match="names/order"):
        restored.extend(x[["B", "A"]], 12, draws=1, check_diagnostics=False)


def test_inconsistent_posterior_metadata_rejected():
    data = np.tile([[0], [1]], (10, 1))
    opt = dMHNOptimizer().load_data_matrix(data, 12)
    model = opt.train(lam=0.02)
    p = opt.sample_posterior(chains=1, warmup=5, draws=5, thin=1, seed=3, check_diagnostics=False)
    p.metadata["model_meta"]["alpha"] *= 2
    with pytest.raises(ValueError, match="normalization"):
        p.extend(data, 12, draws=1)
    model.meta["alpha"] *= 2
    with pytest.raises(ValueError, match="normalization"):
        opt.sample_posterior(draws=1)
