"""CPU likelihood for a dropout MHN.

The gradient comprises the log-theta matrix and the dropout log base rate.
Both derivatives are returned alongside the mean score per enrolled patient.
"""

from ..dmhn._engine import forward, score_grad
from ..dmhn.likelihood import Cohort, gradient_and_score, indices, pack, unpack

cpu_gradient_and_score = gradient_and_score

__all__ = [
    "Cohort",
    "cpu_gradient_and_score",
    "forward",
    "gradient_and_score",
    "indices",
    "pack",
    "score_grad",
    "unpack",
]
