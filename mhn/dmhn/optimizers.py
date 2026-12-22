"""Penalized likelihood fitting and random K-fold cross-validation for dMHNs."""

import csv
import hashlib
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from tqdm.auto import trange

from ._engine import target_grad
from ._validation import ConstantColumnError, binary, integer, positive, support
from .likelihood import Cohort, pack, unpack
from .model import dMHN
from .penalties import DEFAULT_EPS, Penalty, resolve

__all__ = ["CVResult", "ConstantColumnError", "OptimizationError", "cohort_fingerprint", "dMHNOptimizer"]


def cohort_fingerprint(cohort):
    """Identify a cohort by its state counts and dropouts, independent of row order."""
    return hashlib.sha256(cohort.counts.astype("<f8").tobytes() + str(cohort.dropouts).encode()).hexdigest()


class OptimizationError(RuntimeError):
    """The optimizer failed to converge for a training fold or full fit."""


@dataclass
class CVResult:
    """Cross-validation scores, selected penalty strength and fold assignments."""

    selected_lambda: float
    best_lambda: float
    table: pd.DataFrame
    folds: list
    seed: int | None
    pick_1se: bool

    def save(self, filename):
        self.table.to_csv(filename, index_label="lambda")


class dMHNOptimizer:
    """Fit a dropout MHN with unpenalized log base rates.

    Cross-validation splits dropout outcomes as integer counts and validates
    every training fold before fitting. Genotype rows represent observed patients.
    """

    def __init__(self):
        self._callback = None
        self.data = None
        self.events = None
        self.dropout_count = None
        self.penalty = Penalty.SYM_SPARSE
        self.eps = DEFAULT_EPS
        self.result = None
        self.cv_result_ = None
        self.init_theta = None
        self.init_log_delta0 = None

    def load_data_matrix(self, data, dropout_count=None):
        x, events = binary(data)
        self.data, self.events = x, events
        self.result, self.cv_result_ = None, None
        self.dropout_count = None
        self.init_theta = self.init_log_delta0 = None
        if dropout_count is not None:
            self.set_dropout_count(dropout_count)
        return self

    def load_data_from_dataframe(self, data, dropout_count=None):
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame.")
        return self.load_data_matrix(data, dropout_count)

    def load_data_from_csv(self, filename, dropout_count=None, delimiter=",", **kwargs):
        if "sep" in kwargs:
            if delimiter != ",":
                raise ValueError("Specify sep or delimiter, not both.")
            delimiter = kwargs.pop("sep")
        # Check the header before pandas renames duplicate columns.
        if kwargs.get("header", "infer") in ("infer", 0) and isinstance(delimiter, str) and len(delimiter) == 1:
            with open(filename, encoding=kwargs.get("encoding", "utf-8-sig"), newline="") as handle:
                header = next(csv.reader(handle, delimiter=delimiter), [])
            if len(header) != len(set(header)):
                raise ValueError("Duplicate mutation names in the CSV header.")
        return self.load_data_from_dataframe(pd.read_csv(filename, delimiter=delimiter, **kwargs), dropout_count)

    def set_dropout_count(self, count):
        self.dropout_count = integer(count, "dropout_count", 1)
        self.result, self.cv_result_ = None, None
        return self

    def set_penalty(self, penalty, *, eps=DEFAULT_EPS):
        self.penalty = resolve(penalty)
        self.eps = positive(eps, "eps")
        self.result, self.cv_result_ = None, None
        return self

    def set_device(self, device):
        name = str(getattr(device, "name", device)).upper()
        if name not in {"CPU", "AUTO"}:
            raise ValueError("dMHN supports CPU and AUTO devices only.")
        return self

    def set_init_theta(self, init, log_delta0=None):
        """Set a starting matrix and optional dropout log base, without changing priors."""
        if init is None:
            self.init_theta = self.init_log_delta0 = None
            return self
        if isinstance(init, dMHN):
            if log_delta0 is not None:
                raise ValueError("A dMHN initialization already contains log_delta0.")
            log_delta0, init = init.log_delta0, init.log_theta
        self.init_theta = np.asarray(init, dtype=float).copy()
        self.init_log_delta0 = None if log_delta0 is None else float(log_delta0)
        pack(self.init_theta, 0.0 if self.init_log_delta0 is None else self.init_log_delta0)
        if self.data is not None and self.init_theta.shape != self.get_theta_shape():
            raise ValueError("Initial matrix shape differs from the loaded mutation panel.")
        return self

    @property
    def training_data(self):
        return None if self.data is None else self.data.copy()

    def get_theta_shape(self):
        if self.data is None:
            raise ValueError("Load data before requesting the parameter shape.")
        n = self.data.shape[1]
        return (n + 1, n)

    def get_default_init_theta(self):
        self._validate()
        return unpack(self._initial(self.data, self.dropout_count), self.data.shape[1])[0]

    def get_default_init_log_delta0(self):
        self._validate()
        return float(np.log(self.dropout_count / len(self.data)))

    def get_data_properties(self):
        if self.data is None:
            return {}
        burden = self.data.sum(axis=1)
        return {
            "samples": len(self.data),
            "events": self.data.shape[1],
            "dropout_count": self.dropout_count,
            "enrolled": None if self.dropout_count is None else len(self.data) + self.dropout_count,
            "occurred events per sample": {
                "mean": float(burden.mean()),
                "median": float(np.median(burden)),
                "max": int(burden.max()),
                "min": int(burden.min()),
            },
            "event statistics": pd.DataFrame(
                {"Total": self.data.sum(axis=0), "Frequency": self.data.mean(axis=0)}, index=self.events
            ),
        }

    def set_callback_func(self, callback=None):
        """Pass a copy of the packed parameters to the callback at each full-data iteration."""
        if callback is not None and not callable(callback):
            raise TypeError("callback must be callable or None.")
        self._callback = callback
        return self

    def set_restriction(self, restriction=None):
        if restriction is not None:
            raise NotImplementedError("dMHN does not support parameter restrictions.")
        return self

    def _validate(self):
        if self.data is None:
            raise ValueError("Load the binary sequenced-patient data first.")
        if self.dropout_count is None:
            raise ValueError("Provide the exact empirical dropout_count before fitting.")
        support(self.data, self.events)
        integer(self.dropout_count, "dropout_count", 1)

    @staticmethod
    def _initial(data, dropouts):
        n = data.shape[1]
        f = data.mean(axis=0)
        m = np.zeros((n + 1, n))
        # Initialize from independent mutation odds under state-independent dropout.
        np.fill_diagonal(m[:n], np.log(f) - np.log1p(-f) + np.log1p(dropouts / len(data)))
        return pack(m, np.log(dropouts / len(data)))

    def _fit(self, data, dropouts, lam, *, initial=None, maxit=5000, reltol=1e-12, gtol=1e-6, context="Fit"):
        c = Cohort.from_data(data, dropouts)
        initial = self._initial(data, dropouts) if initial is None else np.asarray(initial, dtype=float)
        unpack(initial, c.n)
        alpha = c.size * lam
        maxit = integer(maxit, "maxit", 1)
        reltol = positive(reltol, "reltol")
        gtol = positive(gtol, "gtol")

        def objective(beta):
            value, grad = target_grad(beta, c.n, c.counts, c.dropouts, alpha, self.eps, self.penalty.value)
            if not np.isfinite(value) or not np.all(np.isfinite(grad)):
                raise FloatingPointError(f"{context}: nonfinite objective at an unbounded trial point.")
            return -value / c.size, -grad / c.size

        result = minimize(
            objective,
            initial,
            method="L-BFGS-B",
            jac=True,
            callback=None
            if self._callback is None or context.startswith("CV")
            else lambda b: self._callback(b.copy()),
            options={"maxiter": int(maxit), "ftol": reltol, "gtol": gtol, "maxls": 50, "maxcor": 20},
        )
        if not result.success:
            raise OptimizationError(
                f"{context} did not converge after {result.nit} iterations: {result.message}. "
                "Check maxit, the data and the initialization."
            )
        return result, c

    def cross_validate(
        self,
        lambda_vector=None,
        nfolds=5,
        seed=None,
        pick_1se=True,
        *,
        lambda_min=None,
        lambda_max=None,
        steps=9,
        maxit=5000,
        reltol=1e-12,
        gtol=1e-6,
        show_progressbar=False,
    ):
        """Select lambda by mean held-out log likelihood per enrolled patient.

        With pick_1se=True, choose the largest lambda within one standard error
        of the best mean score. Return scores and the exact split in a CVResult.
        """
        self._validate()
        nfolds = integer(nfolds, "nfolds", 2)
        if nfolds > len(self.data):
            raise ValueError("nfolds cannot exceed the number of sequenced patients.")
        if seed is not None:
            integer(seed, "seed")
        self.cv_result_ = None
        size = len(self.data) + self.dropout_count
        if lambda_vector is None:
            if (lambda_min is None) != (lambda_max is None):
                raise ValueError("Set both lambda_min and lambda_max, or neither.")
            lo = (0.1 / size) if lambda_min is None else positive(lambda_min, "lambda_min")
            hi = (10.0 / size) if lambda_max is None else positive(lambda_max, "lambda_max")
            if hi <= lo:
                raise ValueError("lambda_max must exceed lambda_min.")
            lambdas = np.exp(np.linspace(np.log(lo + 1e-10), np.log(hi + 1e-10), integer(steps, "steps", 2)))
        else:
            lambdas = np.asarray(lambda_vector, dtype=float)
            if lambdas.ndim != 1 or not len(lambdas) or not np.all(np.isfinite(lambdas)) or np.any(lambdas <= 0):
                raise ValueError("lambda_vector must be a nonempty vector of finite positive values.")
            lambdas = lambdas.copy()

        # Match the upstream shuffle and round-robin fold assignment.
        permutation = np.arange(len(self.data))
        rng = np.random if seed is None else np.random.RandomState(seed)
        rng.shuffle(permutation)
        labels = np.arange(len(self.data)) % nfolds
        heldouts = [permutation[labels == k] for k in range(nfolds)]
        dropout_parts = np.full(nfolds, self.dropout_count // nfolds, dtype=int)
        dropout_parts[: self.dropout_count % nfolds] += 1
        folds = []
        for k, heldout in enumerate(heldouts):
            train = permutation[labels != k]
            support(
                self.data[train],
                self.events,
                context=f"Cross-validation training fold {k + 1}/{nfolds}",
                fold=k + 1,
            )
            train_d = self.dropout_count - int(dropout_parts[k])
            if train_d < 1:
                raise ValueError(
                    f"Cross-validation training fold {k + 1}/{nfolds} has no dropout outcomes. "
                    "The dropout log base rate has no finite optimum."
                )
            folds.append(
                {
                    "train": train,
                    "validation": heldout,
                    "train_dropouts": train_d,
                    "validation_dropouts": int(dropout_parts[k]),
                }
            )
        scores = np.zeros((len(lambdas), nfolds))
        for k in trange(nfolds, desc="Cross-Validation Folds", disable=not show_progressbar):
            fold = folds[k]
            train, val = self.data[fold["train"]], self.data[fold["validation"]]
            initial = None
            if self.init_theta is not None:
                initial = pack(
                    self.init_theta,
                    np.log(fold["train_dropouts"] / len(train))
                    if self.init_log_delta0 is None
                    else self.init_log_delta0,
                )
            for j in trange(len(lambdas), desc="Lambda Evaluation", leave=False, disable=not show_progressbar):
                lam = lambdas[j]
                result, _ = self._fit(
                    train,
                    fold["train_dropouts"],
                    lam,
                    initial=initial,
                    maxit=maxit,
                    reltol=reltol,
                    gtol=gtol,
                    context=f"CV fold {k + 1}, lambda={lam:g}",
                )
                scores[j, k] = Cohort.from_data(val, fold["validation_dropouts"]).score_and_gradient(
                    result.x, mean=True
                )[0]

        means = scores.mean(axis=1)
        se = scores.std(axis=1, ddof=0) / np.sqrt(nfolds)
        best = int(np.argmax(means))
        eligible = np.flatnonzero(means >= means[best] - se[best])
        chosen = int(eligible[np.argmax(lambdas[eligible])]) if pick_1se else best
        table = pd.DataFrame(scores, index=lambdas, columns=[f"fold_{k + 1}" for k in range(nfolds)])
        table["mean_score"], table["standard_error"] = means, se
        table["best"], table["selected"] = False, False
        table.iloc[best, table.columns.get_loc("best")] = True
        table.iloc[chosen, table.columns.get_loc("selected")] = True
        table.index.name = "lambda"
        cv = CVResult(float(lambdas[chosen]), float(lambdas[best]), table, folds, seed, bool(pick_1se))
        self.cv_result_ = cv
        if len(lambdas) > 1 and not lambdas.min() < lambdas[chosen] < lambdas.max():
            warnings.warn("Selected lambda is at a grid boundary. Inspect or extend the grid.", UserWarning)
        return cv

    def lambda_from_cv(
        self,
        lambda_min=None,
        lambda_max=None,
        steps=9,
        nfolds=5,
        lambda_vector=None,
        show_progressbar=False,
        return_lambda_scores=False,
        pick_1se=True,
        *,
        seed=None,
        return_lambda_table=False,
        **kwargs,
    ):
        """Return the selected lambda and optionally the fold scores.

        The default range is 0.1/N to 10/N for N enrolled patients. With seed=None,
        np.random.seed controls the shuffle. An explicit seed uses a local RNG.
        """
        cv = self.cross_validate(
            lambda_vector,
            nfolds,
            seed,
            pick_1se,
            lambda_min=lambda_min,
            lambda_max=lambda_max,
            steps=steps,
            show_progressbar=show_progressbar,
            **kwargs,
        )
        if return_lambda_table:
            return cv.selected_lambda, cv.table
        if return_lambda_scores:
            return cv.selected_lambda, pd.DataFrame(
                {
                    "Lambda Value": cv.table.index,
                    "Mean Score": cv.table.mean_score.to_numpy(),
                    "Standard Error": cv.table.standard_error.to_numpy(),
                }
            )
        return cv.selected_lambda

    def train(
        self,
        lam=None,
        maxit=5000,
        trace=False,
        reltol=1e-12,
        round_result=False,
        *,
        gtol=1e-6,
        n_starts=1,
        seed=None,
        cv_kwargs=None,
    ):
        """Fit the MAP model using a fixed lambda or a cross-validated choice.

        With lam=None, reuse the current cross-validation result or run
        cross_validate with cv_kwargs. Keep the best of n_starts fits.
        """
        self._validate()
        self.result = None
        if round_result:
            raise ValueError("Posterior inference requires full precision. Only round values for display.")
        if lam is None:
            if self.cv_result_ is None:
                self.cross_validate(**({} if cv_kwargs is None else cv_kwargs))
            lam = self.cv_result_.selected_lambda
        lam = positive(lam, "lam")
        n_starts = integer(n_starts, "n_starts", 1)
        base = self._initial(self.data, self.dropout_count)
        if self.init_theta is not None:
            base = pack(self.init_theta, base[-1] if self.init_log_delta0 is None else self.init_log_delta0)
        rng = np.random.default_rng(seed)
        results = []
        for k in range(n_starts):
            initial = base if k == 0 else base + rng.normal(0, 0.5, size=base.size)
            r, c = self._fit(
                self.data,
                self.dropout_count,
                lam,
                initial=initial,
                maxit=maxit,
                reltol=reltol,
                gtol=gtol,
                context=f"Final fit {k + 1}/{n_starts}",
            )
            results.append(r)
            if trace:
                print(f"Fit {k + 1}: objective={r.fun:.9g}, iterations={r.nit}", flush=True)
        best = min(results, key=lambda r: r.fun)
        matrix, delta0 = unpack(best.x, c.n)
        meta = {
            "penalty": self.penalty.name,
            "penalty_eps": self.eps,
            "lambda": lam,
            "alpha": c.size * lam,
            "normalization": "per_enrolled_patient",
            "log_base_prior": "flat",
            "mask": None,
            "n_observed": c.observed,
            "dropout_count": c.dropouts,
            "cohort_fingerprint": cohort_fingerprint(c),
            "optimization_success": bool(best.success),
            "optimization_message": str(best.message),
            "iterations": int(best.nit),
            "objective": float(best.fun),
            "gradient_inf_norm": float(np.max(np.abs(best.jac))),
            "n_starts": n_starts,
            "start_objectives": [float(r.fun) for r in results],
        }
        if self.cv_result_ is not None:
            meta["cv"] = {
                "seed": self.cv_result_.seed,
                "nfolds": len(self.cv_result_.folds),
                "selected_lambda": self.cv_result_.selected_lambda,
                "best_lambda": self.cv_result_.best_lambda,
                "pick_1se": self.cv_result_.pick_1se,
            }
        self.result = dMHN(matrix, delta0, self.events, meta)
        return self.result

    def get_result(self):
        if self.result is None:
            raise ValueError("No fitted model is available.")
        return self.result

    def sample_posterior(self, **kwargs):
        """Sample the fitted model with :func:`mhn.dmhn.mcmc.sample_posterior`."""
        from .mcmc import sample_posterior

        return sample_posterior(self.get_result(), self.data, self.dropout_count, **kwargs)
