"""Dropout Mutual Hazard Networks."""

from ._validation import ConstantColumnError
from .mcmc import Posterior, sample_posterior
from .model import Simulation, dMHN
from .optimizers import CVResult, OptimizationError, dMHNOptimizer
from .penalties import Penalty

__all__ = [
    "DMHNMCMC",
    "CVResult",
    "ConstantColumnError",
    "OptimizationError",
    "Penalty",
    "Posterior",
    "Simulation",
    "dMHN",
    "dMHNOptimizer",
    "sample_posterior",
]


def __getattr__(name):
    # The native controller imports the optimizers while mhn is being initialized.
    if name == "DMHNMCMC":
        from ..mcmc.dropout import DMHNMCMC

        return DMHNMCMC
    raise AttributeError(name)
