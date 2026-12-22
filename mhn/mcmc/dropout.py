"""MALA sampling for the dropout MHN."""

from __future__ import annotations

import copy

import numpy as np

from ..dmhn._engine import penalty_grad, score_grad, target_grad
from ..dmhn._validation import integer, positive
from ..dmhn.mcmc import Posterior, _posterior_inputs, mala_chain
from ..dmhn.model import dMHN
from .kernels import MALAKernel
from .mcmc import MCMC


class DMHNMCMC(MCMC):
    """Sample a fitted dMHN using the MCMC interface.

    Supply a fitted optimizer or a model with its observed data and dropout count.
    Each row of ``log_thetas`` holds the flattened matrix followed by
    ``log_delta0``. Use :meth:`to_posterior` to obtain the matrix and scalar
    views of the samples after burn-in.
    """

    def __init__(
        self,
        *,
        optimizer=None,
        mhn_model=None,
        data=None,
        dropout_count=None,
        penalty=None,
        log_prior=None,
        n_chains=10,
        step_size="auto",
        kernel_class=MALAKernel,
        thin=100,
        seed=None,
        initial_scale=0.5,
    ):
        if kernel_class is not MALAKernel:
            raise NotImplementedError("dMHN supports only MALAKernel.")
        if penalty is not None or log_prior is not None:
            raise ValueError("dMHN uses the penalty saved during fitting.")
        if optimizer is not None:
            if any(v is not None for v in (mhn_model, data, dropout_count)):
                raise ValueError("Provide either optimizer or the model, data and dropout_count.")
            mhn_model = optimizer.get_result()
            data, dropout_count = optimizer.training_data, optimizer.dropout_count
        if not isinstance(mhn_model, dMHN) or data is None or dropout_count is None:
            raise ValueError("Provide a fitted dMHN, data and dropout_count.")
        x, cohort, self.lam, self.eps, self._penalty = _posterior_inputs(
            data, dropout_count, mhn_model.events, mhn_model.meta
        )
        self.model = copy.deepcopy(mhn_model)
        self.optimizer = None
        self._bin_datamatrix = x
        self.data = cohort
        self.dropout_count = cohort.dropouts
        self.n_samples, self.n_events = cohort.size, cohort.n
        self._log_prior = None
        self.omhn = False
        self.dmhn = True
        self.matrix_shape = self.model.log_theta.shape
        self.size = self.model.parameters.size
        self.shape = (1, self.size)  # MALAKernel needs a product equal to packed length.

        self.n_chains = integer(n_chains, "n_chains", 1)
        self.thin = integer(thin, "thin", 1)
        self.initial_scale = positive(initial_scale, "initial_scale", zero=True)
        self.seed = seed
        self.kernel_class = kernel_class
        if isinstance(step_size, str):
            if step_size != "auto":
                raise ValueError("step_size must be 'auto', positive, or a vector of positive chain steps.")
            self.step_size = step_size
        else:
            h = np.asarray(step_size, dtype=float)
            if h.ndim == 0:
                self.step_size = positive(float(h), "step_size")
            elif h.shape == (self.n_chains,) and np.all(np.isfinite(h)) and np.all(h > 0):
                self.step_size = h.copy()
            else:
                raise ValueError("step_size vector must have one positive finite entry per chain.")

        seeds = np.random.SeedSequence(seed).spawn(self.n_chains + 1)
        self.rng = np.random.default_rng(seeds[0])
        self.kernel_rngs = [np.random.default_rng(s) for s in seeds[1:]]
        self.initial_step = None
        self.log_thetas = np.empty((self.n_chains, 0, self.size))
        self._log_targets = np.empty((self.n_chains, 0))
        self._accepted_blocks = np.empty((self.n_chains, 0), dtype=np.int64)
        self._invalid_blocks = np.empty((self.n_chains, 0), dtype=np.int64)
        self._tuning_info = []
        self.log_prior_hessian = None

    def grad_and_log_likelihood(self, beta):
        value, grad = score_grad(np.asarray(beta).ravel(), self.n_events, self.data.counts, self.dropout_count)
        return grad, float(value)

    def _penalty_and_grad(self, beta):
        return penalty_grad(np.asarray(beta).ravel(), self.n_events, self.eps, self._penalty.value)

    def log_prior(self, beta):
        value, _ = self._penalty_and_grad(beta)
        return float(-self.lam * value)

    def log_prior_grad(self, beta):
        _, grad = self._penalty_and_grad(beta)
        return -self.lam * grad

    def _target(self, beta):
        return target_grad(
            beta,
            self.n_events,
            self.data.counts,
            self.dropout_count,
            self.lam,
            self.eps,
            self._penalty.value,
        )

    def _take_initial_step(self):
        if self.initial_step is None:
            self.initial_step = self.model.parameters[None, None, :] + self.rng.laplace(
                scale=self.initial_scale, size=(self.n_chains, 1, self.size)
            )
        if self.initial_step.shape != (self.n_chains, 1, self.size):
            raise ValueError("initial_step must be (n_chains, 1, n*(n+1)+1), including log_delta0.")
        if not np.all(np.isfinite(self.initial_step)):
            raise ValueError("initial_step must be finite.")

    def _chain_step_size(self, chain):
        if isinstance(self.step_size, str):
            return 0.01
        if isinstance(self.step_size, float):
            return self.step_size
        return float(self.step_size[chain])

    def tune_stepsize(
        self,
        n_steps=1000,
        burn_in=0.6,
        target_acceptance="auto",
        max_trials=10,
        verbose=True,
        tol=0.02,
    ):
        """Adapt step sizes during a discarded pilot of n_steps per chain.

        The fixed-length pilot ignores the MCMC grid search options
        burn_in, max_trials and tol.
        """
        if self.log_thetas.shape[1]:
            raise ValueError("Step-size adaptation is restricted to the discarded pilot before sampling.")
        self._take_initial_step()
        n_steps = integer(n_steps, "n_steps", 1)
        acceptance = 0.574 if target_acceptance == "auto" else float(target_acceptance)
        self._tuning_info = []
        for k, rng in enumerate(self.kernel_rngs):
            draws, _, info = mala_chain(
                self._target,
                self.initial_step[k, 0],
                draws=1,
                warmup=n_steps,
                step_size=self._chain_step_size(k),
                target_accept=acceptance,
                rng=rng,
            )
            self.initial_step[k, 0] = draws[-1]
            self._tuning_info.append(info)
        self.step_size = np.array([info["step_size"] for info in self._tuning_info])
        return self.step_size.copy()

    def _run(self, n_steps, verbose):
        """Record the final state and proposal counts in each thinning block."""
        count = n_steps // self.thin
        draws = np.empty((self.n_chains, count, self.size))
        logp = np.empty((self.n_chains, count))
        accepted_blocks = np.zeros((self.n_chains, count), dtype=np.int64)
        invalid_blocks = np.zeros_like(accepted_blocks)
        previous = self.log_thetas if self.log_thetas.shape[1] else self.initial_step
        for k, rng in enumerate(self.kernel_rngs):
            if verbose:
                print(f"MALA chain {k + 1}/{self.n_chains}", flush=True)
            kernel = self.kernel_class(
                step_size=self._chain_step_size(k),
                grad_and_log_likelihood=self.grad_and_log_likelihood,
                log_prior=self.log_prior,
                log_prior_grad=self.log_prior_grad,
                shape=self.shape,
                rng=rng,
            )
            x = previous[k, -1].copy()
            result = kernel.get_params(x)
            for block in range(count):
                for _ in range(self.thin):
                    x, result, ratio, accepted = kernel.one_step(x, result, return_info=True)
                    accepted_blocks[k, block] += accepted
                    invalid_blocks[k, block] += int(np.isnan(ratio))
                draws[k, block] = x
                logp[k, block] = result.log_likelihood + result.log_prior

        self.log_thetas = np.concatenate((self.log_thetas, draws), axis=1)
        self._log_targets = np.concatenate((self._log_targets, logp), axis=1)
        self._accepted_blocks = np.concatenate((self._accepted_blocks, accepted_blocks), axis=1)
        self._invalid_blocks = np.concatenate((self._invalid_blocks, invalid_blocks), axis=1)

    def _burn_in_count(self, burn_in):
        if isinstance(burn_in, float):
            if not 0 <= burn_in < 1:
                raise ValueError("Fractional burn_in must lie in [0, 1).")
            return int(burn_in * self.log_thetas.shape[1])
        return integer(burn_in, "burn_in")

    def run(self, stopping_crit="r_hat", max_steps=None, check_interval=1000, burn_in=0.2, verbose=True):
        if stopping_crit not in ("r_hat", "ESS", None) and not callable(stopping_crit):
            raise ValueError("stopping_crit must be r_hat, ESS, None, or a callable.")
        if max_steps is not None:
            max_steps = integer(max_steps, "max_steps")
            if max_steps == 0:
                return self.log_thetas
            if max_steps % self.thin:
                raise ValueError("max_steps must be a multiple of thin.")
        check_interval = integer(check_interval, "check_interval", 1)
        if check_interval % self.thin:
            raise ValueError("check_interval must be a multiple of thin.")
        # MCMC.run recomputes fractional burn-in as the sample grows.
        self._burn_in_count(burn_in)
        return super().run(stopping_crit, max_steps, check_interval, burn_in, verbose)

    def acceptance(self, burn_in=0.2, chain_id=None):
        """Count accepted proposals after burn-in and before thinning."""
        n = self.log_thetas.shape[1]
        burn = self._burn_in_count(burn_in)
        values = (
            self._accepted_blocks[:, burn:].sum(axis=1) / ((n - burn) * self.thin)
            if n > burn
            else np.full(self.n_chains, np.nan)
        )
        if chain_id is not None:
            k = integer(chain_id, "chain_id")
            if k >= self.n_chains:
                raise ValueError("chain_id out of range.")
            return float(values[k])
        return values

    def to_posterior(self, burn_in=0.2):
        """Return retained samples in the dMHN save/plot/continuation format."""
        n = self.log_thetas.shape[1]
        burn = self._burn_in_count(burn_in)
        if n <= burn:
            raise ValueError("No posterior draws remain after burn-in.")
        info = []
        proposals = (n - burn) * self.thin
        for k, rng in enumerate(self.kernel_rngs):
            accepted = int(self._accepted_blocks[k, burn:].sum())
            info.append(
                {
                    "step_size": self._chain_step_size(k),
                    "acceptance_rate": accepted / proposals,
                    "accepted": accepted,
                    "proposals": proposals,
                    "warmup_acceptance_rate": None,
                    "invalid_proposals": int(self._invalid_blocks[k, burn:].sum()),
                    "tuning_bound_hits": 0,
                    "rng_state": copy.deepcopy(rng.bit_generator.state),
                }
            )
        metadata = {
            "model_meta": copy.deepcopy(self.model.meta),
            "draws": n - burn,
            "warmup": burn * self.thin,
            "thin": self.thin,
            "chains": self.n_chains,
            "seed": self.seed,
            "chain_info": info,
            "metric": "identity",
            "initial_scale": self.initial_scale,
            "source": "native mhn.mcmc.kernels.MALAKernel",
            "acceptance_counter_scope": "post-burn-in proposals, before thinning",
            "tuning": copy.deepcopy(self._tuning_info),
            "target": "full cohort log likelihood - N_enrolled * lambda * smoothed effect penalty",
            "conditioning": "lambda, penalty, feature panel, exact cohort counts held fixed",
        }
        return Posterior(
            self.log_thetas[:, burn:].copy(),
            self._log_targets[:, burn:].copy(),
            self.model.events.copy(),
            metadata,
        )

    def __getstate__(self):
        return self.__dict__.copy()

    def __setstate__(self, state):
        self.__dict__.update(state)
