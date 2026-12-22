"""Exact log-domain recurrences for the dMHN likelihood and its gradient."""

import os

import numpy as np

try:
    if os.environ.get("DMHN_DISABLE_NUMBA") == "1":
        raise ImportError
    from numba import njit

    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False

    def njit(*args, **kwargs):
        return lambda f: f


@njit(cache=True)
def forward(beta, n):
    """Compute log rates and state probabilities in order of increasing state index.

    lq, ld and la hold mutation, dropout and total exit log rates. lr is the log
    probability of reaching each state and lu includes subsequent observation.
    lz and lp are the overall log probabilities of observation and dropout.
    """
    size = 1 << n
    lq = np.full((size, n), -np.inf)
    ld, la = np.zeros(size), np.zeros(size)
    for s in range(size):
        d = beta[-1]
        for j in range(n):
            if s & (1 << j):
                d += beta[n * n + j]
        ld[s] = d
        a = np.logaddexp(0.0, d)
        for i in range(n):
            if not s & (1 << i):
                q = beta[i * n + i]
                for j in range(n):
                    if s & (1 << j):
                        q += beta[i * n + j]
                lq[s, i] = q
                a = np.logaddexp(a, q)
        la[s] = a
    lr = np.full(size, -np.inf)
    lr[0] = 0.0
    for s in range(size):
        for i in range(n):
            if not s & (1 << i):
                child = s | (1 << i)
                lr[child] = np.logaddexp(lr[child], lr[s] + lq[s, i] - la[s])
    lu = lr - la
    lz, lp = -np.inf, -np.inf
    for s in range(size):
        lz = np.logaddexp(lz, lu[s])
        lp = np.logaddexp(lp, lu[s] + ld[s])
    return lq, ld, la, lr, lu, lz, lp


@njit(cache=True)
def score_grad(beta, n, counts, dropouts, conditional=False):
    """Return the joint or observation-conditional log likelihood and its gradient."""
    lq, ld, la, lr, lu, lz, lp = forward(beta, n)
    size = 1 << n
    # Adjoint variables for the log reach probability and each log rate.
    ar, aa, ad = np.zeros(size), np.zeros(size), np.zeros(size)
    aq = np.zeros((size, n))
    score, observed = 0.0, np.sum(counts)
    for s in range(size):
        if counts[s] > 0:
            score += counts[s] * lu[s]
        if conditional:
            w = counts[s] - observed * np.exp(lu[s] - lz)
            ar[s], aa[s] = w, -w
        else:
            w = dropouts * np.exp(lu[s] + ld[s] - lp)
            ar[s], aa[s], ad[s] = counts[s] + w, -counts[s] - w, w
    if conditional:
        score -= observed * lz
    elif dropouts > 0:
        score += dropouts * lp
    # Each parent index is smaller than its child, so reverse order accumulates
    # all incoming derivatives before propagating them to the parents.
    for s in range(size - 1, 0, -1):
        for i in range(n):
            if s & (1 << i):
                p = s ^ (1 << i)
                flow = ar[s] * np.exp(lr[p] + lq[p, i] - la[p] - lr[s])
                ar[p] += flow
                aq[p, i] += flow
                aa[p] -= flow
    grad = np.zeros(beta.size)
    for s in range(size):
        dd = ad[s] + aa[s] * np.exp(ld[s] - la[s])
        grad[-1] += dd
        for j in range(n):
            if s & (1 << j):
                grad[n * n + j] += dd
        for i in range(n):
            if not s & (1 << i):
                dq = aq[s, i] + aa[s] * np.exp(lq[s, i] - la[s])
                grad[i * n + i] += dq
                for j in range(n):
                    if s & (1 << j):
                        grad[i * n + j] += dq
    return score, grad


@njit(cache=True)
def penalty_grad(beta, n, eps, kind=0):
    """Smoothed symsparse (0), L1 (1), or effects-only L2 (2).

    Smoothing adds eps under the square root. All log base-rate derivatives are zero.
    """
    grad, value = np.zeros(beta.size), 0.0
    if kind == 0:
        for i in range(n):
            for j in range(i + 1, n):
                a, b = beta[i * n + j], beta[j * n + i]
                root = np.sqrt(0.5 * ((a - b) ** 2 + a * a + b * b) + eps)
                value += root
                grad[i * n + j], grad[j * n + i] = (2 * a - b) / (2 * root), (2 * b - a) / (2 * root)
    else:
        for i in range(n):
            for j in range(n):
                if i != j:
                    v = beta[i * n + j]
                    if kind == 1:
                        root = np.sqrt(v * v + eps)
                        value += root
                        grad[i * n + j] = v / root
                    else:
                        value += v * v
                        grad[i * n + j] = 2 * v
    for j in range(n):
        v = beta[n * n + j]
        if kind == 2:
            value += v * v
            grad[n * n + j] = 2 * v
        else:
            root = np.sqrt(v * v + eps)
            value += root
            grad[n * n + j] = v / root
    return value, grad


@njit(cache=True)
def target_grad(beta, n, counts, dropouts, alpha, eps, kind):
    """Log posterior and gradient with alpha equal to cohort size times lambda."""
    value, grad = score_grad(beta, n, counts, dropouts)
    p, pg = penalty_grad(beta, n, eps, kind)
    return value - alpha * p, grad - alpha * pg
