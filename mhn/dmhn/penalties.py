"""Regularization of interaction and dropout effects in a dMHN."""

from enum import Enum

import numpy as np

from ._engine import penalty_grad
from ._validation import positive
from .likelihood import pack

DEFAULT_EPS = 1e-5


class Penalty(Enum):
    """Penalty codes used by the likelihood engine."""

    SYM_SPARSE = 0
    L1 = 1
    L2 = 2


def resolve(value):
    if isinstance(value, Penalty):
        return value
    name = str(getattr(value, "name", value)).lower().replace("_", "").replace("-", "")
    penalties = {"symsparse": Penalty.SYM_SPARSE, "l1": Penalty.L1, "l2": Penalty.L2}
    if name not in penalties:
        raise ValueError("Choose symsparse, L1, or effects-only L2.")
    return penalties[name]


def value_and_gradient(matrix, penalty=Penalty.SYM_SPARSE, eps=DEFAULT_EPS):
    """Return the penalty and matrix gradient, leaving all log base rates unpenalized."""
    beta = pack(matrix, 0.0)
    n = np.asarray(matrix).shape[1]
    value, grad = penalty_grad(beta, n, positive(eps, "eps"), resolve(penalty).value)
    return float(value), grad[:-1].reshape(n + 1, n)


def sym_sparse(matrix, eps=DEFAULT_EPS):
    return value_and_gradient(matrix, eps=eps)[0]


def sym_sparse_deriv(matrix, eps=DEFAULT_EPS):
    return value_and_gradient(matrix, eps=eps)[1]
