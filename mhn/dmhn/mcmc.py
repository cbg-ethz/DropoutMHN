"""MALA sampling and diagnostics for the posterior fitted by dMHNOptimizer."""

import copy
import json
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._engine import target_grad
from ._validation import binary, check_columns, integer, positive, support
from .likelihood import Cohort, unpack
from .model import _json, dMHN
from .optimizers import cohort_fingerprint
from .penalties import DEFAULT_EPS, resolve


class ConvergenceWarning(UserWarning):
    """One or more posterior diagnostics failed the requested thresholds."""


def _posterior_inputs(data, dropout_count, events, meta):
    """Validate one common target for new chains, continuations and the MCMC controller."""
    check_columns(data, events)
    x, _ = binary(data, n=len(events))
    support(x, events)
    cohort = Cohort.from_data(x, integer(dropout_count, "dropout_count", 1))
    if "lambda" not in meta or "penalty" not in meta:
        raise ValueError("MALA requires a fitted model with a saved penalty and lambda.")
    if meta.get("cohort_fingerprint") != cohort_fingerprint(cohort):
        raise ValueError("The supplied cohort differs from the fitted cohort.")
    alpha = cohort.size * positive(meta["lambda"], "lambda")
    if (
        meta.get("normalization") != "per_enrolled_patient"
        or meta.get("log_base_prior") != "flat"
        or not np.isclose(meta.get("alpha", np.nan), alpha, rtol=1e-12, atol=0)
    ):
        raise ValueError("Inconsistent saved likelihood or prior normalization.")
    eps = positive(meta.get("penalty_eps", DEFAULT_EPS), "eps")
    return x, cohort, alpha, eps, resolve(meta["penalty"])


def _convergence_report(summary, rhat_limit=1.01, min_ess=400):
    """Aggregate the parameter diagnostics in a Posterior.summary() table."""
    rhat = summary.rhat.to_numpy()
    bulk = summary.ess_bulk.to_numpy()
    tail = summary.ess_tail.to_numpy()
    passed = bool(
        np.all(np.isfinite(rhat))
        and np.all(rhat < rhat_limit)
        and np.all(np.isfinite(bulk))
        and np.all(bulk >= min_ess)
        and np.all(np.isfinite(tail))
        and np.all(tail >= min_ess)
    )
    return {
        "passed": passed,
        "max_rhat": float(np.max(rhat)),
        "min_ess_bulk": float(np.min(bulk)),
        "min_ess_tail": float(np.min(tail)),
        "rhat_limit": rhat_limit,
        "ess_limit": min_ess,
    }


def mala_chain(
    logp_and_grad, initial, *, draws, warmup=0, thin=1, step_size=0.01, target_accept=0.574, scale=None, rng=None
):
    """Run a fixed-metric Metropolis-adjusted Langevin chain.

    For step size h, the proposal covariance is h * diag(scale) and the drift
    is h / 2 * scale * gradient. Adapt h only during discarded warmup.
    Rejections repeat the current state and count toward the thinning interval.
    """
    draws, warmup, thin = integer(draws, "draws", 1), integer(warmup, "warmup"), integer(thin, "thin", 1)
    h = positive(step_size, "step_size")
    if not 0 < target_accept < 1:
        raise ValueError("target_accept must lie strictly between zero and one.")
    rng = np.random.default_rng(rng)
    x = np.array(initial, dtype=float, copy=True)
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("The initial state must be a finite vector.")
    scale = np.ones_like(x) if scale is None else np.asarray(scale, dtype=float)
    if scale.shape != x.shape or np.any(scale <= 0) or not np.all(np.isfinite(scale)):
        raise ValueError("scale must be a positive, finite diagonal metric with one value per parameter.")
    value, grad = logp_and_grad(x)
    if not np.isfinite(value) or not np.all(np.isfinite(grad)):
        raise ValueError("The initial log posterior and gradient must be finite.")
    samples, logp = np.empty((draws, x.size)), np.empty(draws)
    accepted = warm_accepted = invalid = stored = 0
    h_bound_hits = 0
    for step in range(warmup + draws * thin):
        mean = x + 0.5 * h * scale * grad
        proposal = mean + np.sqrt(h * scale) * rng.normal(size=x.size)
        p_value, p_grad = logp_and_grad(proposal)
        valid = np.isfinite(p_value) and np.all(np.isfinite(p_grad)) and np.all(np.isfinite(proposal))
        probability = 0.0
        if valid:
            reverse_mean = proposal + 0.5 * h * scale * p_grad
            log_ratio = (
                p_value
                - value
                + (np.sum((proposal - mean) ** 2 / scale) - np.sum((x - reverse_mean) ** 2 / scale)) / (2 * h)
            )
            if np.isfinite(log_ratio):
                probability = np.exp(min(0.0, log_ratio))
            elif log_ratio == np.inf:
                probability = 1.0
        else:
            invalid += 1
        take = rng.uniform() < probability
        if take:
            x, value, grad = proposal, float(p_value), p_grad
        if step < warmup:
            warm_accepted += int(take)
            eta = min(0.1, (step + 10.0) ** (-0.6))
            logh = np.log(h) + eta * (probability - target_accept)
            # Bound only the log step size during adaptation.
            if logh < -30 or logh > 10:
                h_bound_hits += 1
            h = np.exp(np.clip(logh, -30, 10))
        else:
            accepted += int(take)
            if (step - warmup + 1) % thin == 0:
                samples[stored], logp[stored] = x, value
                stored += 1
    info = {
        "step_size": float(h),
        "acceptance_rate": accepted / (draws * thin),
        "warmup_acceptance_rate": warm_accepted / warmup if warmup else None,
        "invalid_proposals": invalid,
        "tuning_bound_hits": h_bound_hits,
        "rng_state": rng.bit_generator.state,
        "accepted": accepted,
        "proposals": draws * thin,
    }
    return samples, logp, info


@dataclass
class Posterior:
    """MALA draws of shape (chains, retained draws, n * (n + 1) + 1)."""

    samples: np.ndarray
    log_posterior: np.ndarray
    events: list
    metadata: dict

    @property
    def n_events(self):
        return len(self.events)

    @property
    def log_theta(self):
        n = self.n_events
        return self.samples[..., :-1].reshape(*self.samples.shape[:2], n + 1, n)

    @property
    def log_delta0(self):
        return self.samples[..., -1]

    @property
    def parameter_names(self):
        n = self.n_events
        result = []
        for i in range(n + 1):
            for j in range(n):
                if i == n:
                    result.append(f"dropout_effect[{self.events[j]}]")
                elif i == j:
                    result.append(f"log_base[{self.events[i]}]")
                else:
                    result.append(f"effect[{self.events[j]} -> {self.events[i]}]")
        return result + ["log_delta0"]

    def summary(self, interval=0.90, *, diagnostics=True):
        """Summarize marginal draws with equal-tailed intervals and optional chain diagnostics."""
        if not 0 < interval < 1:
            raise ValueError("interval must lie between zero and one.")
        flat = self.samples.reshape(-1, self.samples.shape[-1])
        a = (1 - interval) / 2
        lower, median, upper = np.quantile(flat, [a, 0.5, 1 - a], axis=0)
        frame = pd.DataFrame(
            {
                "mean": flat.mean(axis=0),
                "sd": flat.std(axis=0, ddof=1),
                "lower": lower,
                "median": median,
                "upper": upper,
            },
            index=self.parameter_names,
        )
        if diagnostics:
            import arviz as az

            rhats, bulk, tail = [], [], []
            for j in range(flat.shape[1]):
                x = self.samples[:, :, j]
                rhats.append(float(az.rhat(x, method="rank")) if x.shape[0] >= 2 and x.shape[1] >= 4 else np.nan)
                bulk.append(float(az.ess(x, method="bulk")) if x.shape[1] >= 4 else np.nan)
                tail.append(float(az.ess(x, method="tail", prob=0.05)) if x.shape[1] >= 4 else np.nan)
            frame["rhat"], frame["ess_bulk"], frame["ess_tail"] = rhats, bulk, tail
        frame.index.name = "parameter"
        return frame

    def check_convergence(self, rhat_limit=1.01, min_ess=400, *, warn=True):
        """Check rank-normalized R-hat, bulk ESS and tail ESS for every parameter.

        Each R-hat must fall below rhat_limit and both ESS values must reach
        min_ess. The check also fails if any diagnostic is undefined.
        """
        report = _convergence_report(self.summary(), rhat_limit, min_ess)
        if warn and not report["passed"]:
            warnings.warn(
                "MALA convergence checks failed. Inspect the per-parameter diagnostics with summary().",
                ConvergenceWarning,
                stacklevel=2,
            )
        return report

    def extend(self, data, dropout_count, *, draws=2000, check_diagnostics=True, show_progress=False):
        """Return a new Posterior containing the stored draws and additional draws.

        Supply the original data and exact dropout count to reconstruct the target.
        Each chain resumes with its saved RNG state, step size, thinning and metric.
        """
        model_meta = self.metadata.get("model_meta", {})
        _, c, alpha, eps, penalty = _posterior_inputs(data, dropout_count, self.events, model_meta)
        draws = integer(draws, "draws", 1)
        metric = self.metadata.get("metric", "identity")
        scale = None if isinstance(metric, str) and metric == "identity" else np.asarray(metric, dtype=float)

        def target(beta):
            return target_grad(beta, c.n, c.counts, c.dropouts, alpha, eps, penalty.value)

        metadata = copy.deepcopy(self.metadata)
        arrays, lps, infos = [], [], []
        old_draws = self.samples.shape[1]
        thin = integer(metadata["thin"], "thin", 1)
        if len(metadata["chain_info"]) != self.samples.shape[0]:
            raise ValueError("The posterior does not contain matching per-chain continuation metadata.")
        for k, old_info in enumerate(metadata["chain_info"]):
            if show_progress:
                print(f"Continuing MALA chain {k + 1}/{self.samples.shape[0]}", flush=True)
            rng = np.random.default_rng()
            rng.bit_generator.state = old_info["rng_state"]
            a, lp, info = mala_chain(
                target,
                self.samples[k, -1],
                draws=draws,
                warmup=0,
                thin=thin,
                step_size=old_info["step_size"],
                scale=scale,
                rng=rng,
            )
            old_proposals = old_info.get("proposals", old_draws * thin)
            old_accepted = old_info.get("accepted", old_info["acceptance_rate"] * old_proposals)
            info["accepted"] += old_accepted
            info["proposals"] += old_proposals
            info["acceptance_rate"] = info["accepted"] / info["proposals"]
            info["warmup_acceptance_rate"] = old_info["warmup_acceptance_rate"]
            info["invalid_proposals"] += old_info["invalid_proposals"]
            info["tuning_bound_hits"] += old_info["tuning_bound_hits"]
            arrays.append(a)
            lps.append(lp)
            infos.append(info)
        metadata["chain_info"] = infos
        metadata["draws"] = old_draws + draws
        metadata.setdefault("extensions", []).append({"additional_draws": draws, "warmup": 0})
        result = Posterior(
            np.concatenate((self.samples, np.array(arrays)), axis=1),
            np.concatenate((self.log_posterior, np.array(lps)), axis=1),
            self.events.copy(),
            metadata,
        )
        if check_diagnostics:
            result.check_convergence()
        return result

    def models(self, max_draws=100, *, random_state=0):
        flat = self.samples.reshape(-1, self.samples.shape[-1])
        maximum = integer(max_draws, "max_draws", 1)
        rng = np.random.default_rng(random_state)
        selected = np.sort(rng.choice(len(flat), size=min(maximum, len(flat)), replace=False))
        for i in selected:
            m, d = unpack(flat[i], self.n_events)
            yield dMHN(m, d, self.events)

    def dropout_probabilities(self, max_draws=500, random_state=0):
        return np.array([m.dropout_probability for m in self.models(max_draws, random_state=random_state)])

    def order_probabilities(self, state, orders=None, max_orders=6, *, max_draws=500, random_state=0):
        models = list(self.models(max_draws, random_state=random_state))
        if orders is None:
            median = np.median(self.samples.reshape(-1, self.samples.shape[-1]), axis=0)
            m, d = unpack(median, self.n_events)
            _, orders = dMHN(m, d, self.events).m_likeliest_orders(state, max_orders, normalize=True)
        orders = [models[0]._order(o) for o in orders]
        active = set(np.flatnonzero(models[0]._state(state)))
        if any(set(o) != active for o in orders):
            raise ValueError("Each candidate order must contain exactly the mutations in state.")
        values = np.array([[m.order_likelihood(o, normalize=True) for o in orders] for m in models])
        return pd.DataFrame(
            {
                "order": orders,
                "events": [tuple(self.events[i] for i in o) for o in orders],
                "lower": np.quantile(values, 0.05, axis=0),
                "median": np.median(values, axis=0),
                "upper": np.quantile(values, 0.95, axis=0),
            }
        )

    def temporal_positions(self, *, max_draws=100, trajectories_per_draw=1000, bins=10, random_state=0):
        """Histograms of relative acquisition time, conditional on event occurrence.

        Trajectories are conditioned on observation before dropout. Bands include
        simulation error. Increase trajectories_per_draw to assess its size
        relative to posterior uncertainty.
        """
        bins = integer(bins, "bins", 2)
        trajectories_per_draw = integer(trajectories_per_draw, "trajectories_per_draw", 1)
        rng = np.random.default_rng(random_state)
        curves = []
        edges = np.linspace(0, 1, bins + 1)
        for m in self.models(max_draws, random_state=random_state):
            sim = m.simulate_cohort(trajectories_per_draw, conditional=True, random_state=rng)
            curves_one = np.full((self.n_events, bins), np.nan)
            for j in range(self.n_events):
                mask = np.isfinite(sim.event_times[:, j]) & (sim.terminal_times > 0)
                relative = sim.event_times[mask, j] / sim.terminal_times[mask]
                if len(relative):
                    counts, _ = np.histogram(relative, bins=edges)
                    curves_one[j] = counts / len(relative)
            curves.append(curves_one)
        return edges, np.array(curves)

    def mutation_risks(self, states, time_horizon=1.0, *, stop_at_dropout=False, max_draws=100, random_state=0):
        check_columns(states, self.events)
        x, _ = binary(states, n=self.n_events)
        unique, inverse = np.unique(x, axis=0, return_inverse=True)
        result = []
        for m in self.models(max_draws, random_state=random_state):
            risks = np.array([m.mutation_risks(s, time_horizon, stop_at_dropout=stop_at_dropout) for s in unique])
            result.append(risks[inverse])
        return np.array(result)

    def save(self, filename):
        metadata = dict(self.metadata)
        metadata.update({"format": "dMHN-posterior", "format_version": 1, "events": self.events})
        # A file handle prevents NumPy from appending an extra .npz suffix.
        with open(filename, "wb") as handle:
            np.savez_compressed(
                handle,
                samples=self.samples,
                log_posterior=self.log_posterior,
                metadata=json.dumps(metadata, default=_json, allow_nan=False),
            )

    @classmethod
    def load(cls, filename):
        with np.load(filename, allow_pickle=False) as saved:
            meta = json.loads(str(saved["metadata"]))
            if meta.get("format") != "dMHN-posterior" or meta.get("format_version") != 1:
                raise ValueError("Not a supported dMHN posterior file.")
            samples, lp = saved["samples"].copy(), saved["log_posterior"].copy()
        n = len(meta["events"])
        if samples.ndim != 3 or samples.shape[-1] != n * (n + 1) + 1 or lp.shape != samples.shape[:2]:
            raise ValueError("Invalid posterior array shapes.")
        if not np.all(np.isfinite(samples)) or not np.all(np.isfinite(lp)):
            raise ValueError("Saved posterior contains nonfinite samples.")
        return cls(samples, lp, meta["events"], meta)

    def plot_parameter_intervals(self, **kwargs):
        from .plotting import plot_posterior_matrix

        return plot_posterior_matrix(self, **kwargs)

    def animate_parameters(self, filename, *, fps=30, duration=10.0, random_state=0, dpi=120, overwrite=False):
        """Export a GIF of full posterior draws along a closed similarity tour.

        The Euclidean distance uses all log parameters, including log_delta0.
        Each frame displays a stored draw with fixed color limits. The .meta.json
        sidecar records draw indices, order, color limits and GIF delays.
        See :func:`mhn.dmhn.animation.animate_parameters` for options.
        """
        from .animation import animate_parameters

        return animate_parameters(
            self, filename, fps=fps, duration=duration, random_state=random_state, dpi=dpi, overwrite=overwrite
        )

    def animate_hypercube(
        self,
        states,
        filename,
        *,
        fps=30,
        duration=10.0,
        random_state=0,
        layout_seed=1729,
        dpi=96,
        overwrite=False,
        **plot_options,
    ):
        """GIF of exact patient flows for individual stored posterior draws.

        Frames share a layout, event palette, patient counts and edge order
        based on mean flow across all retained draws. A closed approximate TSP
        tour orders frames by Hellinger distance between normalized edge flows.
        See :func:`mhn.dmhn.hypercube_animation.animate_hypercube` for options.
        """
        from .hypercube_animation import animate_hypercube

        return animate_hypercube(
            self,
            states,
            filename,
            fps=fps,
            duration=duration,
            random_state=random_state,
            layout_seed=layout_seed,
            dpi=dpi,
            overwrite=overwrite,
            **plot_options,
        )

    def animate_combined(
        self,
        states,
        filename,
        *,
        fps=30,
        duration=10.0,
        random_state=0,
        layout_seed=1729,
        parameter_dpi=120,
        hypercube_dpi=96,
        overwrite=False,
        gap_pixels=18,
        matrix_scale=0.35,
        **plot_options,
    ):
        """GIF of posterior parameter matrices and hypercube flows side by side.

        Frames use the Hellinger order from animate_hypercube. Both panels
        show the same stored draw. The matrix body height as a fraction of
        the hypercube axes height is set by matrix_scale.
        """
        from .combined_animation import animate_combined

        return animate_combined(
            self,
            states,
            filename,
            fps=fps,
            duration=duration,
            random_state=random_state,
            layout_seed=layout_seed,
            parameter_dpi=parameter_dpi,
            hypercube_dpi=hypercube_dpi,
            overwrite=overwrite,
            gap_pixels=gap_pixels,
            matrix_scale=matrix_scale,
            **plot_options,
        )

    def animate_combined_by_parameters(
        self,
        states,
        filename,
        *,
        fps=30,
        duration=10.0,
        random_state=0,
        layout_seed=1729,
        parameter_dpi=120,
        hypercube_dpi=96,
        overwrite=False,
        gap_pixels=18,
        matrix_scale=0.35,
        **plot_options,
    ):
        """GIF of posterior parameter matrices and hypercube flows side by side.

        Use the layout of animate_combined and order frames by the Euclidean
        distance between parameter vectors, as in animate_parameters.
        """
        from .combined_animation_parameters import animate_combined_by_parameters

        return animate_combined_by_parameters(
            self,
            states,
            filename,
            fps=fps,
            duration=duration,
            random_state=random_state,
            layout_seed=layout_seed,
            parameter_dpi=parameter_dpi,
            hypercube_dpi=hypercube_dpi,
            overwrite=overwrite,
            gap_pixels=gap_pixels,
            matrix_scale=matrix_scale,
            **plot_options,
        )

    def plot_parameter_dispersion(self, **kwargs):
        from .plotting import plot_posterior_dispersion

        return plot_posterior_dispersion(self, **kwargs)

    def plot_trace(self, **kwargs):
        from .plotting import plot_trace

        return plot_trace(self, **kwargs)

    def plot_dropout_base(self, **kwargs):
        from .plotting import plot_dropout_base

        return plot_dropout_base(self, **kwargs)

    def plot_temporal_positions(self, **kwargs):
        from .plotting import plot_temporal_positions

        return plot_temporal_positions(self, **kwargs)

    def plot_mutation_risks(self, states, event, **kwargs):
        from .plotting import plot_mutation_risks

        return plot_mutation_risks(self, states, event, **kwargs)


def sample_posterior(
    model,
    data,
    dropout_count,
    *,
    draws=2000,
    warmup=3000,
    thin=10,
    chains=4,
    step_size=0.01,
    target_accept=0.574,
    initial_scale=0.5,
    initial_states=None,
    scale=None,
    seed=None,
    check_diagnostics=True,
    show_progress=False,
):
    """Sample the fitted model's posterior with lambda held fixed.

    Each chain discards warmup proposals before retaining draws spaced thin
    proposals apart. The flat log base rate priors are improper, so chains start
    from Laplace perturbations of the MAP by default. Use initial_states to
    check sensitivity to starting points.
    """
    _, c, alpha, eps, penalty = _posterior_inputs(data, dropout_count, model.events, model.meta)
    chains = integer(chains, "chains", 1)
    initial_scale = positive(initial_scale, "initial_scale", zero=True)
    seeds = np.random.SeedSequence(seed).spawn(chains)
    initial = model.parameters
    if initial_states is not None:
        initial_states = np.asarray(initial_states, dtype=float)
        if initial_states.shape != (chains, len(initial)) or not np.all(np.isfinite(initial_states)):
            raise ValueError("initial_states must have shape (chains, n * (n + 1) + 1) and be finite.")

    def target(beta):
        return target_grad(beta, c.n, c.counts, c.dropouts, alpha, eps, penalty.value)

    sample_arrays, lp_arrays, infos = [], [], []
    for k, child in enumerate(seeds):
        rng = np.random.default_rng(child)
        start = (
            initial + rng.laplace(0, initial_scale, size=initial.size)
            if initial_states is None
            else initial_states[k]
        )
        if show_progress:
            print(f"MALA chain {k + 1}/{chains}", flush=True)
        samples, lp, info = mala_chain(
            target,
            start,
            draws=draws,
            warmup=warmup,
            thin=thin,
            step_size=step_size,
            target_accept=target_accept,
            scale=scale,
            rng=rng,
        )
        sample_arrays.append(samples)
        lp_arrays.append(lp)
        infos.append(info)
    metadata = {
        "model_meta": copy.deepcopy(model.meta),
        "draws": int(draws),
        "warmup": int(warmup),
        "thin": int(thin),
        "chains": chains,
        "seed": seed,
        "target_accept": float(target_accept),
        "chain_info": infos,
        "initial_scale": initial_scale,
        "metric": "identity" if scale is None else np.asarray(scale).tolist(),
        "target": "full cohort log likelihood - N_enrolled * lambda * smoothed effect penalty",
        "conditioning": "lambda, penalty, feature panel, and exact cohort counts held fixed",
    }
    result = Posterior(np.array(sample_arrays), np.array(lp_arrays), model.events.copy(), metadata)
    if check_diagnostics:
        result.check_convergence()
    return result


def __getattr__(name):
    # Import lazily to avoid a circular dependency with mhn.optimizers.
    if name == "DMHNMCMC":
        from ..mcmc.dropout import DMHNMCMC

        return DMHNMCMC
    raise AttributeError(name)
