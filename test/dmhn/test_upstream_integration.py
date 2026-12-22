"""Check integration with the classical and observation MHN models and optimizers."""

import pickle
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import mhn
from mhn import model, optimizers
from mhn.dmhn._engine import penalty_grad, target_grad
from mhn.dmhn.likelihood import Cohort, pack
from mhn.dmhn.mcmc import Posterior, mala_chain
from mhn.mcmc import DMHNMCMC, MCMC, smMALAKernel
from mhn.training import likelihood_dmhn, penalties_dmhn, penalties_omhn


@pytest.fixture
def opt():
    data = pd.DataFrame(np.tile([[0, 0], [1, 0], [0, 1], [1, 1]], (8, 1)), columns=["A", "B"])
    return optimizers.Optimizer(optimizers.MHNType.dMHN).load_data_matrix(data, 16)


def test_factory_and_exports(opt):
    from mhn.dmhn import DMHNMCMC as exported_controller
    from mhn.dmhn.mcmc import DMHNMCMC as module_controller

    assert exported_controller is module_controller is DMHNMCMC
    assert isinstance(opt, optimizers.dMHNOptimizer)
    assert isinstance(optimizers.Optimizer(), optimizers.oMHNOptimizer)
    assert isinstance(optimizers.Optimizer(optimizers.MHNType.cMHN), optimizers.cMHNOptimizer)
    assert mhn.dMHN is model.dMHN
    fitted = opt.train(lam=0.02)
    assert isinstance(fitted, model.dMHN)
    assert opt.result is fitted
    assert opt.get_result() is fitted
    assert opt.get_theta_shape() == (3, 2)
    assert opt.get_data_properties()["enrolled"] == 48
    assert opt.Penalty is optimizers.Penalty
    assert opt.set_penalty(opt.Penalty.SYM_SPARSE).set_device(opt.Device.CPU) is opt


@pytest.mark.parametrize("n", [1, 2, 4, 8])
@pytest.mark.parametrize("eps", [1e-5, 1e-3])
def test_symsparse_exact_parity_with_omhn_penalty(n, eps):
    matrix = np.random.default_rng(n).normal(size=(n + 1, n))
    np.testing.assert_allclose(
        penalties_dmhn.sym_sparse(matrix, eps), penalties_omhn.sym_sparse(matrix, eps), rtol=1e-14
    )
    np.testing.assert_allclose(
        penalties_dmhn.sym_sparse_deriv(matrix, eps),
        penalties_omhn.sym_sparse_deriv(matrix, eps),
        rtol=1e-14,
        atol=1e-16,
    )
    base_changed = matrix.copy()
    np.fill_diagonal(base_changed, np.arange(n) * 100 - 200)
    assert penalties_dmhn.sym_sparse(base_changed, eps) == penalties_dmhn.sym_sparse(matrix, eps)
    _, g = penalty_grad(pack(matrix, 600), n, eps, 0)
    assert g[-1] == 0
    assert np.all(np.diag(g[:-1].reshape(n + 1, n)[:n]) == 0)


def test_likelihood_entry_point_has_separate_scalar_gradient(opt):
    b = opt._initial(opt.data, opt.dropout_count)
    gm, gd, score = likelihood_dmhn.cpu_gradient_and_score(
        b[:-1].reshape(3, 2), b[-1], opt.data, opt.dropout_count
    )
    c = Cohort.from_data(opt.data, opt.dropout_count)
    value, gradient = c.score_and_gradient(b, mean=True)
    np.testing.assert_allclose(np.r_[gm.ravel(), gd], gradient)
    assert score == value


def test_same_fold_construction_as_cmhn(opt, monkeypatch):
    """Compare arrays passed to actual upstream CV, not only a hand-written rule."""
    native = optimizers.cMHNOptimizer().load_data_matrix(opt.data)
    actual = []

    def native_train(self, *args, **kwargs):
        actual.append(self.training_data.copy())
        self._result = model.cMHN(np.zeros((2, 2)))

    monkeypatch.setattr(optimizers.cMHNOptimizer, "train", native_train)
    native._gradient_and_score_func = lambda theta, data: (theta * 0, 0.0)
    np.random.seed(91)
    with pytest.warns(UserWarning):
        native.lambda_from_cv(lambda_vector=np.array([0.01, 0.02]), nfolds=5)

    def fake_fit(data, dropout_count, lam, **kwargs):
        return SimpleNamespace(x=opt._initial(data, dropout_count)), Cohort.from_data(data, dropout_count)

    monkeypatch.setattr(opt, "_fit", fake_fit)
    np.random.seed(91)
    with pytest.warns(UserWarning):
        cv = opt.cross_validate([0.01, 0.02], nfolds=5)
    for k, fold in enumerate(cv.folds):
        np.testing.assert_array_equal(actual[2 * k], opt.data[fold["train"]])
    # Also preserve upstream's population-SD one-SE convention.
    scores = cv.table.filter(regex="^fold_").to_numpy()
    np.testing.assert_allclose(cv.table.standard_error, scores.std(axis=1, ddof=0) / np.sqrt(5))


def test_native_lambda_signature_and_unsorted_grid(opt, monkeypatch):
    def fake(data, d, lam, **kwargs):
        return SimpleNamespace(x=opt._initial(data, d)), Cohort.from_data(data, d)

    monkeypatch.setattr(opt, "_fit", fake)
    with pytest.warns(UserWarning):
        lam, table = opt.lambda_from_cv(None, None, 9, 5, np.array([0.08, 0.01, 0.03]), False, True, True, seed=14)
    assert lam == 0.08
    assert list(table.columns) == ["Lambda Value", "Mean Score", "Standard Error"]
    np.testing.assert_array_equal(table["Lambda Value"], [0.08, 0.01, 0.03])
    with pytest.raises(ValueError, match="both"):
        opt.lambda_from_cv(lambda_min=0.01)


def test_csv_delimiter_callback_and_full_precision(opt, tmp_path):
    csv = tmp_path / "data.csv"
    pd.DataFrame(opt.data, columns=opt.events).to_csv(csv, index=False, sep=";")
    opt.load_data_from_csv(csv, 16, delimiter=";")
    calls = []
    opt.set_callback_func(lambda beta: calls.append(beta))
    matrix = opt.get_default_init_theta()
    d0 = opt.get_default_init_log_delta0()
    opt.set_init_theta(matrix, d0)
    fit = opt.train(0.02, 2000, False)
    assert calls and calls[0].shape == (7,)
    np.testing.assert_array_equal(opt.init_theta, matrix)
    assert fit.log_theta.shape == (3, 2)
    with pytest.raises(ValueError, match="round"):
        opt.train(0.02, round_result=True)
    with pytest.raises(NotImplementedError):
        opt.set_restriction(np.ones((3, 2)))


@pytest.mark.parametrize("logarithmic", [False, True])
def test_native_heatmap_contains_learned_dropout_base(logarithmic):
    m = model.dMHN(np.zeros((3, 2)), -1.234, ["A", "B"])
    images = m.plot(logarithmic=logarithmic, annot=True)
    base = np.asarray(images[0].get_array())[:, 0]
    expected = np.array([0.0, 0.0, -1.234])
    np.testing.assert_allclose(base, expected if logarithmic else np.exp(expected))
    assert [x.get_text() for x in images[0].axes.get_yticklabels()][-1] == "Dropout"
    plt.close("all")


def test_native_tree_and_orders_dispatch(opt, monkeypatch):
    m = opt.train(0.02)
    calls = []
    original = model.cMHN.plot_order_tree

    def spy(self, *args, **kwargs):
        calls.append(kwargs["orderings"])
        return original(self, *args, **kwargs)

    monkeypatch.setattr(model.cMHN, "plot_order_tree", spy)
    ax = m.plot_order_tree(states=opt.training_data, min_number_of_occurrence=1, max_event_num=1)
    assert calls and len(calls[0]) == len(opt.data)
    assert any(len(order) == 2 for order in calls[0])  # truncate paths, don't drop patients
    m.plot_orders(states=opt.data[:4])
    assert "Observed wild type" in " ".join(t.get_text() for t in ax.texts)
    plt.close("all")


def test_native_mala_factory_target_and_posterior(opt, tmp_path):
    fitted = opt.train(0.02)
    s = MCMC(optimizer=opt, n_chains=2, thin=2, seed=9, step_size=0.005)
    assert isinstance(s, DMHNMCMC)
    assert s.size == 7
    beta = fitted.parameters + 0.1
    grad, value = s.grad_and_log_likelihood(beta)
    v, g = target_grad(beta, 2, s.data.counts, 16, 48 * 0.02, opt.eps, 0)
    assert value + s.log_prior(beta) == pytest.approx(v, abs=1e-12)
    np.testing.assert_allclose(grad + s.log_prior_grad(beta), g, atol=1e-13)
    s.run(stopping_crit=None, max_steps=40, check_interval=20, verbose=False)
    assert s.log_thetas.shape == (2, 20, 7)
    assert s.rhat(0.0).shape == (7,)
    assert s.ess(0.0).shape == (7,)
    assert s.acceptance(chain_id=1) == s.acceptance()[1]
    p = s.to_posterior(burn_in=0.1)
    assert p.log_theta.shape == (2, 18, 3, 2) and p.log_delta0.shape == (2, 18)
    p.save(tmp_path / "posterior.npz")
    restored = Posterior.load(tmp_path / "posterior.npz")
    np.testing.assert_array_equal(restored.samples, p.samples)
    extended = restored.extend(opt.data, 16, draws=4, check_diagnostics=False)
    assert extended.samples.shape == (2, 22, 7)
    with pytest.raises(ValueError, match="differs"):
        MCMC(mhn_model=fitted, data=opt.data, dropout_count=15)
    with pytest.raises(NotImplementedError):
        MCMC(optimizer=opt, kernel_class=smMALAKernel)
    with pytest.raises(ValueError, match="saved"):
        MCMC(optimizer=opt, penalty=opt.Penalty.SYM_SPARSE)


def test_native_kernel_and_explicit_warmup_engine_agree(opt):
    fit = opt.train(0.02)
    sampler = MCMC(optimizer=opt, n_chains=1, thin=1, step_size=0.005, seed=1)
    sampler.initial_step = fit.parameters[None, None, :].copy()
    sampler.kernel_rngs = [np.random.default_rng(73)]
    sampler.run(stopping_crit=None, max_steps=30, check_interval=30, verbose=False)
    samples, lp, info = mala_chain(
        sampler._target, fit.parameters, draws=30, warmup=0, step_size=0.005, rng=np.random.default_rng(73)
    )
    np.testing.assert_allclose(sampler.log_thetas[0], samples, atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(sampler._log_targets[0], lp, atol=1e-12)
    assert sampler.acceptance(0.0)[0] == info["acceptance_rate"]


def test_native_sampler_pickle_continuation_and_pilot(opt):
    opt.train(0.02)
    s = MCMC(optimizer=opt, n_chains=2, thin=2, step_size=0.003, seed=15)
    s.run(max_steps=20, check_interval=20, stopping_crit=None, verbose=False)
    saved = pickle.loads(pickle.dumps(s))
    s.run(max_steps=20, check_interval=20, stopping_crit=None, verbose=False)
    saved.run(max_steps=20, check_interval=20, stopping_crit=None, verbose=False)
    np.testing.assert_array_equal(saved.log_thetas, s.log_thetas)
    with pytest.raises(ValueError, match="discarded pilot"):
        saved.tune_stepsize()
    auto = MCMC(optimizer=opt, n_chains=2, thin=2, seed=15)
    auto.tune_stepsize(n_steps=30, verbose=False)
    auto.run(max_steps=20, check_interval=20, stopping_crit="r_hat", verbose=False)
    assert auto.log_thetas.shape == (2, 10, 7)
    assert len(auto._tuning_info) == 2


def test_native_mcmc_stopping_with_new_arviz():
    """Covers conversion APIs not reached by upstream stopping_crit=None tests."""
    x = np.tile([[0], [1]], (10, 1)).astype(np.int32)
    o = optimizers.cMHNOptimizer().load_data_matrix(x)
    o.train(0.02)
    for criterion in ["r_hat", "ESS"]:
        sampler = MCMC(optimizer=o, n_chains=2, thin=2, step_size=0.001, seed=3)
        sampler.run(max_steps=40, check_interval=20, stopping_crit=criterion, verbose=False)
        assert sampler.log_thetas.shape[-1] == 1
