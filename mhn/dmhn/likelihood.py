"""Cohort likelihood with an exact empirical dropout count."""

from dataclasses import dataclass

import numpy as np

from ._engine import score_grad
from ._validation import binary, integer, parameters


def pack(log_theta, log_delta0):
    """Flatten the log parameter matrix in row order, then append log_delta0."""
    m, d = parameters(log_theta, log_delta0)
    return np.r_[m.ravel(), d]


def unpack(beta, n):
    """Recover the (n + 1, n) matrix and scalar dropout log base rate."""
    beta = np.asarray(beta, dtype=float)
    if beta.shape != (n * (n + 1) + 1,) or not np.all(np.isfinite(beta)):
        raise ValueError("Incorrect shape or nonfinite packed log parameters.")
    return beta[:-1].reshape(n + 1, n).copy(), float(beta[-1])


def indices(data):
    """Encode each genotype as a state index with mutation 0 in the lowest bit."""
    x, _ = binary(data, empty=True)
    return x.astype(np.int64) @ (1 << np.arange(x.shape[1], dtype=np.int64))


@dataclass(frozen=True)
class Cohort:
    """Observed genotype counts indexed by state and an aggregate dropout count."""

    counts: np.ndarray
    n: int
    observed: int
    dropouts: int

    @classmethod
    def from_data(cls, data, dropout_count):
        x, _ = binary(data, empty=True)
        d = integer(dropout_count, "dropout_count")
        if len(x) + d == 0:
            raise ValueError("The cohort is empty.")
        counts = np.bincount(indices(x), minlength=1 << x.shape[1]).astype(float)
        counts.flags.writeable = False
        return cls(counts, x.shape[1], len(x), d)

    @property
    def size(self):
        return self.observed + self.dropouts

    def score_and_gradient(self, beta, *, mean=False, conditional=False):
        """Evaluate the joint or observation-conditional log likelihood and gradient.

        With mean=True, the joint score uses the number of enrolled patients.
        The conditional score uses the number of observed patients.
        """
        beta = np.asarray(beta, dtype=float)
        unpack(beta, self.n)
        if conditional and self.observed == 0:
            raise ValueError("Conditional likelihood needs sequenced patients.")
        value, grad = score_grad(beta, self.n, self.counts, self.dropouts, conditional)
        if not np.isfinite(value) or not np.all(np.isfinite(grad)):
            raise FloatingPointError("The log likelihood or its gradient is nonfinite.")
        denom = (self.observed if conditional else self.size) if mean else 1
        return float(value / denom), grad / denom


def gradient_and_score(log_theta, log_delta0, data, dropout_count, *, mean=True):
    """Return the matrix gradient, dropout log base gradient and log likelihood."""
    c = Cohort.from_data(data, dropout_count)
    score, grad = c.score_and_gradient(pack(log_theta, log_delta0), mean=mean)
    return grad[:-1].reshape(c.n + 1, c.n), float(grad[-1]), score
