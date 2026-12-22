import itertools

import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative

from mhn.dmhn import dMHN
from mhn.dmhn._engine import forward, penalty_grad
from mhn.dmhn.likelihood import Cohort, indices


def reference(matrix, delta0):
    n = matrix.shape[1]
    states = (np.arange(1 << n)[:, None] >> np.arange(n)) & 1
    q = np.zeros((1 << n, 1 << n))
    d = np.exp(delta0 + states @ matrix[-1])
    for s, state in enumerate(states):
        for i in range(n):
            if not state[i]:
                rate = np.exp(matrix[i, i] + matrix[i] @ state)
                q[s | (1 << i), s] += rate
                q[s, s] -= rate
    p0 = np.eye(1 << n)[:, 0]
    u = np.linalg.solve(np.eye(1 << n) + np.diag(d) - q, p0)
    return u, d * u, q


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("seed", [3, 8])
def test_dense_reference(n, seed):
    rng = np.random.default_rng(seed)
    matrix, base = rng.normal(0, 0.8, (n + 1, n)), rng.normal()
    m = dMHN(matrix, base)
    u, drop, _q = reference(matrix, base)
    np.testing.assert_allclose(m.distribution(conditional=False), u, rtol=3e-13, atol=1e-15)
    np.testing.assert_allclose(m.dropout_distribution(), drop, rtol=3e-13, atol=1e-15)
    np.testing.assert_allclose(m.distribution(), u / u.sum(), rtol=3e-13, atol=1e-15)
    assert abs(m.observation_probability + m.dropout_probability - 1) < 3e-14


@pytest.mark.parametrize("n", [1, 2, 3, 4])
@pytest.mark.parametrize("conditional", [False, True])
def test_gradient(n, conditional):
    rng = np.random.default_rng(n + 80)
    x = rng.integers(0, 2, (60, n))
    c = Cohort.from_data(x, 27)
    beta = rng.normal(0, 0.8, n * (n + 1) + 1)
    _value, grad = c.score_and_gradient(beta, conditional=conditional)
    numeric = approx_derivative(lambda b: c.score_and_gradient(b, conditional=conditional)[0], beta).ravel()
    np.testing.assert_allclose(grad, numeric, rtol=2e-6, atol=2e-7)


@pytest.mark.parametrize("kind", [0, 1, 2])
def test_penalty_gradient_and_flat_bases(kind):
    n = 4
    b = np.random.default_rng(1).normal(size=n * (n + 1) + 1)
    value, g = penalty_grad(b, n, 1e-5, kind)
    numeric = approx_derivative(lambda x: penalty_grad(x, n, 1e-5, kind)[0], b).ravel()
    np.testing.assert_allclose(g, numeric, rtol=1e-6, atol=1e-7)
    assert g[-1] == 0
    assert np.all(g[np.arange(n) * (n + 1)] == 0)
    changed = b.copy()
    changed[-1] += 100
    changed[np.arange(n) * (n + 1)] -= 200
    assert penalty_grad(changed, n, 1e-5, kind)[0] == value


def test_joint_factorization_and_normalization():
    m = dMHN(np.array([[-0.5, 1], [0.6, -1], [-0.4, 0.9]]), -1)
    x = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [1, 1]], dtype=int)
    c = Cohort.from_data(x, 3)
    joint = c.score_and_gradient(m.parameters)[0]
    conditional = c.score_and_gradient(m.parameters, conditional=True)[0]
    assert joint == pytest.approx(
        conditional + 5 * np.log(m.observation_probability) + 3 * np.log(m.dropout_probability)
    )
    mean, gmean = c.score_and_gradient(m.parameters, mean=True)
    full, gfull = c.score_and_gradient(m.parameters)
    assert mean * 8 == pytest.approx(full)
    np.testing.assert_allclose(gmean * 8, gfull)


def test_neutral_dropout_rescaled_cmhn():
    n = 3
    a = np.array([[-1, 0.3, -0.2], [0.4, -0.8, 0.1], [0.5, -0.7, 0.2], [0, 0, 0.0]])
    m = dMHN(a, -0.3)
    _u, _drop, q = reference(a, -0.3)
    expected = np.linalg.solve(np.eye(1 << n) - q / (1 + np.exp(-0.3)), np.eye(1 << n)[:, 0])
    np.testing.assert_allclose(m.distribution(), expected)
    assert m.dropout_probability == pytest.approx(np.exp(-0.3) / (1 + np.exp(-0.3)))


@pytest.mark.parametrize("scale", [20, 100, 800])
def test_log_domain_extremes(scale):
    n = 3
    b = np.random.default_rng(60).normal(size=n * (n + 1) + 1) * scale
    c = Cohort.from_data(np.tile([[0, 0, 0], [1, 0, 1], [1, 1, 1]], (3, 1)), 20)
    score, g = c.score_and_gradient(b)
    assert np.isfinite(score) and np.all(np.isfinite(g))
    f = forward(b, n)
    assert np.logaddexp(f[-2], f[-1]) == pytest.approx(0, abs=2e-11)


def test_bit_order():
    assert list(indices([[0, 0], [1, 0], [0, 1], [1, 1]])) == [0, 1, 2, 3]


def test_probability_cache_invalidates_after_mutation():
    m = dMHN(np.zeros((3, 2)), 0)
    old = m.distribution()
    m.log_theta[0, 0] = 2
    assert not np.allclose(m.distribution(), old)
    old = m.dropout_probability
    m.log_delta0 = -2
    assert m.dropout_probability != old


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_orders_enumeration(n):
    rng = np.random.default_rng(102 + n)
    m = dMHN(rng.normal(size=(n + 1, n)), rng.normal())
    for s in range(1 << n):
        x = (s >> np.arange(n)) & 1
        active = np.flatnonzero(x)
        orders = list(itertools.permutations(active.tolist()))
        probs = np.array([m.order_likelihood(o, conditional=False) for o in orders])
        assert probs.sum() == pytest.approx(m.compute_marginal_likelihood(x, conditional=False), rel=1e-12)
        probs_cond = np.array([m.order_likelihood(o, normalize=True) for o in orders])
        assert probs_cond.sum() == pytest.approx(1.0, rel=1e-12)
        actual, ordering = m.m_likeliest_orders(x, 5, normalize=True)
        rank = np.argsort(-probs_cond, kind="stable")[:5]
        np.testing.assert_allclose(actual, probs_cond[rank], rtol=1e-12)
        assert ordering.tolist() == [list(orders[j]) for j in rank]
