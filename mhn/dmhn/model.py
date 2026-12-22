"""Dropout MHN distributions, event orders, simulations and model I/O."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from . import _engine
from ._validation import binary, check_columns, integer, names, parameters, positive
from .likelihood import Cohort, indices, pack


def _json(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"Not JSON serializable: {type(obj).__name__}")


@dataclass
class Simulation:
    """Simulated trajectories including latent genotypes at dropout.

    Use observed_data and dropout_count as the inputs for model fitting.
    """

    genotypes: np.ndarray
    observed: np.ndarray
    terminal_times: np.ndarray
    orders: list
    event_times: np.ndarray
    events: list

    @property
    def dropout_count(self):
        return int(np.count_nonzero(~self.observed))

    @property
    def observed_data(self):
        return pd.DataFrame(self.genotypes[self.observed], columns=self.events)


class dMHN:
    """Mutual hazard network with multiplicative dropout and unit observation rate.

    The process starts at the all-zero genotype. The first n rows of log_theta
    contain the mutation log rates and effects. The last row contains the
    dropout effects. The scalar log_delta0 is the dropout log base rate.
    """

    _terminal_event_label = "Dropout"

    def __init__(self, log_theta, log_delta0, events=None, meta=None):
        self.log_theta, self.log_delta0 = parameters(log_theta, log_delta0)
        self.events = names(events, self.log_theta.shape[1])
        self.meta = {} if meta is None else dict(meta)
        self._key, self._cache = None, None

    @property
    def n_events(self):
        return self.log_theta.shape[1]

    @property
    def parameters(self):
        return pack(self.log_theta, self.log_delta0)

    @property
    def dropout_base_rate(self):
        return float(np.exp(self.log_delta0))

    def _forward(self):
        b = self.parameters
        key = b.tobytes()
        if key != self._key:
            result = _engine.forward(b, self.n_events)
            if not np.all(np.isfinite(result[4])) or not np.isfinite(result[-1]):
                raise FloatingPointError("State probabilities are not numerically representable.")
            self._cache, self._key = result, key
        return self._cache

    @property
    def observation_probability(self):
        return float(np.exp(self._forward()[-2]))

    @property
    def dropout_probability(self):
        return float(np.exp(self._forward()[-1]))

    def distribution(self, *, conditional=True, log=False):
        """Return genotype probabilities conditional on observation.

        Set conditional=False for the joint probabilities of genotype and
        observation. Mutation 0 is the least significant bit of the state index.
        """
        result = self._forward()
        values = result[4].copy() - (result[-2] if conditional else 0.0)
        return values if log else np.exp(values)

    def dropout_distribution(self, *, conditional=False, log=False):
        """Return joint genotype and dropout probabilities, optionally conditional on dropout."""
        result = self._forward()
        values = result[4] + result[1] - (result[-1] if conditional else 0.0)
        return values.copy() if log else np.exp(values)

    def _state(self, state):
        if state is None:
            return np.zeros(self.n_events, dtype=np.int32)
        if isinstance(state, (list, tuple)) and (not len(state) or isinstance(state[0], str)):
            x = np.zeros(self.n_events, dtype=np.int32)
            for event in state:
                if event not in self.events:
                    raise ValueError(f"Unknown mutation {event!r}.")
                x[self.events.index(event)] = 1
            return x
        x = np.asarray(state)
        if x.shape != (self.n_events,):
            raise ValueError(f"Expected a binary state of length {self.n_events}.")
        return binary(x[None, :], n=self.n_events)[0][0]

    def compute_marginal_likelihood(self, state, *, conditional=True, log=False):
        s = int(indices(self._state(state)[None, :])[0])
        return float(self.distribution(conditional=conditional, log=log)[s])

    def log_likelihood(self, data, dropout_count=0, *, mean=False, conditional=False):
        self._check_columns(data)
        c = Cohort.from_data(data, dropout_count)
        if c.n != self.n_events:
            raise ValueError("The data and model have different numbers of mutations.")
        return c.score_and_gradient(self.parameters, mean=mean, conditional=conditional)[0]

    def _check_columns(self, data):
        check_columns(data, self.events)

    def parameter_matrix(self, *, logarithmic=True):
        m = self.log_theta.copy() if logarithmic else np.exp(self.log_theta)
        return pd.DataFrame(m, index=self.events + ["Dropout"], columns=self.events)

    def _order(self, order):
        values = list(order)
        if values and isinstance(values[0], str):
            if any(v not in self.events for v in values):
                raise ValueError("Unknown mutation in order.")
            values = [self.events.index(v) for v in values]
        values = [integer(v, "mutation index") for v in values]
        if len(set(values)) != len(values) or any(v >= self.n_events for v in values):
            raise ValueError("An order must contain distinct, valid mutation indices.")
        return tuple(values)

    def order_likelihood(self, order, *, conditional=True, normalize=False, log=False):
        """Probability of this order followed by observation.

        The default conditions on eventual observation. Set normalize=True to
        condition on the exact observed genotype. With normalize=False and
        conditional=False the result is the joint probability.
        """
        order = self._order(order)
        lq, _, la, _, lu, lz, _ = self._forward()
        s, value = 0, 0.0
        for i in order:
            value += lq[s, i] - la[s]
            s |= 1 << i
        value -= la[s]
        value -= lu[s] if normalize else (lz if conditional else 0.0)
        return float(value if log else np.exp(value))

    def m_likeliest_orders(self, state, m=5, normalize=False, *, log=False):
        """Find the m most probable orders for a genotype by dynamic programming."""
        m = integer(m, "m", 1)
        active = np.flatnonzero(self._state(state)).tolist()
        target = sum(1 << i for i in active)
        lq, _, la, _, lu, lz, _ = self._forward()
        dp = {0: [(0.0, ())]}
        for mask in range(1, 1 << len(active)):
            s = sum(1 << active[j] for j in range(len(active)) if mask & (1 << j))
            candidates = []
            for i in active:
                if s & (1 << i):
                    p = s ^ (1 << i)
                    candidates.extend((v + lq[p, i] - la[p], order + (i,)) for v, order in dp[p])
            dp[s] = sorted(candidates, key=lambda item: (-item[0], item[1]))[:m]
        entries = dp[target]
        values = np.array([v - la[target] - (lu[target] if normalize else lz) for v, _ in entries])
        orders = np.array([order for _, order in entries], dtype=np.int32).reshape(len(entries), len(active))
        return (values if log else np.exp(values)), orders

    def likeliest_order(self, state, normalize=False):
        values, orders = self.m_likeliest_orders(state, 1, normalize)
        return float(values[0]), orders[0].copy()

    def most_likely_sequences(self, data):
        self._check_columns(data)
        x, _ = binary(data, n=self.n_events)
        states, counts = np.unique(x, axis=0, return_counts=True)
        rows = []
        for state, count in zip(states, counts):
            probability, order = self.likeliest_order(state, normalize=True)
            rows.append(
                {
                    "genotype": "".join(map(str, state)),
                    "count": int(count),
                    "order": tuple(int(i) for i in order),
                    "events": tuple(self.events[i] for i in order),
                    "probability_given_genotype": probability,
                }
            )
        return pd.DataFrame(rows).sort_values("count", ascending=False, kind="stable").reset_index(drop=True)

    def next_event_probabilities(self, state):
        """Return probabilities for the next mutation, observation or dropout."""
        s = int(indices(self._state(state)[None, :])[0])
        lq, ld, la, *_ = self._forward()
        return pd.Series(
            np.exp(np.r_[lq[s], 0.0, ld[s]] - la[s]),
            index=self.events + ["Observation", "Dropout"],
            name="probability",
        )

    def compute_next_event_probs(self, state, as_dataframe=False, allow_observation=False, allow_dropout=False):
        p = self.next_event_probabilities(state)
        keep = (
            self.events + (["Observation"] if allow_observation else []) + (["Dropout"] if allow_dropout else [])
        )
        p = p.loc[keep]
        if p.sum() == 0:
            raise ValueError("No allowed next event remains.")
        p = p / p.sum()
        return p.to_frame() if as_dataframe else p.to_numpy()

    def sample_artificial_data(self, sample_num, as_dataframe=False, random_state=None):
        """Sample genotypes for sample_num patients conditional on observation."""
        sample_num = integer(sample_num, "sample_num")
        rng = np.random.default_rng(random_state)
        p = self.distribution()
        s = rng.choice(len(p), size=sample_num, p=p / p.sum())
        x = ((s[:, None] >> np.arange(self.n_events)) & 1).astype(np.int32)
        return pd.DataFrame(x, columns=self.events) if as_dataframe else x

    def simulate_cohort(self, sample_num, *, conditional=False, initial_state=None, random_state=None):
        """Gillespie trajectories until observation or dropout.

        With conditional=True, a Doob transform samples trajectories conditional
        on observation. Waiting times retain the original exit rate a(s).
        """
        sample_num = integer(sample_num, "sample_num")
        rng = np.random.default_rng(random_state)
        initial = self._state(initial_state)
        start = int(indices(initial[None, :])[0])
        n = self.n_events
        lq, ld, la, *_ = self._forward()
        lh = np.zeros(1 << n)
        if conditional:
            for s in range((1 << n) - 1, -1, -1):
                terms = [-la[s]]
                terms.extend(lq[s, i] - la[s] + lh[s | (1 << i)] for i in range(n) if not s & (1 << i))
                lh[s] = logsumexp(terms)
        x = np.zeros((sample_num, n), dtype=np.int32)
        observed = np.zeros(sample_num, dtype=bool)
        times = np.zeros(sample_num)
        event_times = np.full((sample_num, n), np.nan)
        event_times[:, initial.astype(bool)] = 0.0
        orders = []
        for r in range(sample_num):
            s, time, order = start, 0.0, []
            while True:
                time += rng.exponential() * np.exp(-la[s])
                if conditional:
                    logp = np.full(n + 2, -np.inf)
                    logp[n] = -la[s] - lh[s]
                    for i in range(n):
                        if not s & (1 << i):
                            logp[i] = lq[s, i] - la[s] + lh[s | (1 << i)] - lh[s]
                else:
                    logp = np.r_[lq[s], 0.0, ld[s]] - la[s]
                p = np.exp(logp - logsumexp(logp))
                event = rng.choice(n + 2, p=p)
                if event >= n:
                    observed[r] = event == n
                    break
                s |= 1 << event
                order.append(int(event))
                event_times[r, event] = time
            x[r] = (s >> np.arange(n)) & 1
            times[r] = time
            orders.append(tuple(order))
        return Simulation(x, observed, times, orders, event_times, self.events.copy())

    def sample_trajectories(
        self,
        trajectory_num,
        initial_state=None,
        output_event_names=False,
        *,
        random_state=None,
        return_event_times=False,
    ):
        result = self.simulate_cohort(
            trajectory_num, conditional=True, initial_state=initial_state, random_state=random_state
        )
        orders = result.orders
        if output_event_names:
            orders = [tuple(self.events[i] for i in order) for order in orders]
        if return_event_times:
            return orders, result.terminal_times, result.event_times
        return orders, result.terminal_times

    def mutation_risks(self, state, time_horizon=1.0, *, stop_at_dropout=False):
        """Compute mutation probabilities at a time horizon with the observation clock removed.

        By default mutations can occur after dropout. With stop_at_dropout=True,
        acquisition must precede both dropout and the horizon. These model-based
        extrapolations assume unchanged treatment and lack clinical calibration.
        """
        from scipy.sparse import csc_matrix
        from scipy.sparse.linalg import expm_multiply

        horizon = positive(time_horizon, "time_horizon", zero=True)
        state = self._state(state)
        n, size = self.n_events, 1 << self.n_events
        if horizon == 0:
            return state.astype(float)
        lq, ld, *_ = self._forward()
        if np.max(lq[np.isfinite(lq)]) > 500 or (stop_at_dropout and np.max(ld) > 500):
            raise FloatingPointError("Rates are too large for the time-domain matrix exponential.")
        rows, cols, values = [], [], []
        dim = 2 * size if stop_at_dropout else size
        for s in range(size):
            total = 0.0
            for i in range(n):
                if not s & (1 << i):
                    q = np.exp(lq[s, i])
                    rows.append(s | (1 << i))
                    cols.append(s)
                    values.append(q)
                    total += q
            if stop_at_dropout:
                d = np.exp(ld[s])
                total += d
                rows.append(size + s)
                cols.append(s)
                values.append(d)
            rows.append(s)
            cols.append(s)
            values.append(-total)
        q = csc_matrix((values, (rows, cols)), shape=(dim, dim))
        p0 = np.zeros(dim)
        p0[int(indices(state[None, :])[0])] = 1.0
        p = expm_multiply(horizon * q, p0)
        if stop_at_dropout:
            p = p[:size] + p[size:]
        bits = (np.arange(size)[:, None] >> np.arange(n)) & 1
        return p @ bits

    def save(self, filename):
        """Save a self-contained JSON file or a CSV with a required .meta.json sidecar."""
        path = Path(filename)
        record = {
            "format": "dMHN",
            "format_version": 1,
            "log_theta": self.log_theta.tolist(),
            "log_delta0": self.log_delta0,
            "events": self.events,
            "meta": self.meta,
        }
        if path.suffix.lower() == ".csv":
            self.parameter_matrix().to_csv(path, float_format="%.17g")
            record.pop("log_theta")
            record["csv_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            path = path.with_suffix(".meta.json")
        path.write_text(json.dumps(record, indent=2, default=_json, allow_nan=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, filename):
        path = Path(filename)
        csv = path.suffix.lower() == ".csv"
        metadata = path.with_suffix(".meta.json") if csv else path
        if not metadata.exists():
            raise ValueError(
                "Missing metadata with the dropout base rate. Check the model file and any CSV sidecar."
            )
        record = json.loads(metadata.read_text(encoding="utf-8"))
        if record.get("format") != "dMHN" or record.get("format_version") != 1:
            raise ValueError("Not a supported dMHN model file.")
        if csv:
            if hashlib.sha256(path.read_bytes()).hexdigest() != record.get("csv_sha256"):
                raise ValueError("CSV and metadata sidecar do not match. Load both from the same save operation.")
            frame = pd.read_csv(path, index_col=0, float_precision="round_trip")
            if list(frame.columns) != record["events"] or list(frame.index) != record["events"] + ["Dropout"]:
                raise ValueError("Inconsistent CSV mutation names or row labels.")
            matrix = frame.to_numpy()
        else:
            matrix = record["log_theta"]
        return cls(matrix, record["log_delta0"], record["events"], record.get("meta"))

    def plot(self, *args, **kwargs):
        """Plot an MHN heatmap with the fitted dropout row and log base rate.

        As with cMHN and oMHN, each returned image exposes its figure via image.axes.figure.
        """
        from ..model import cMHN

        return cMHN.plot(self, *args, **kwargs)

    def plot_orders(self, *, orders=None, states=None, **kwargs):
        from ..model import cMHN

        if orders is None:
            if states is None:
                raise ValueError("Provide orders or sequenced states.")
            self._check_columns(states)
            x, _ = binary(states, n=self.n_events)
            orders = [tuple(self.likeliest_order(row)[1]) for row in x]
        elif states is not None:
            raise ValueError("Provide orders or states, not both.")
        orders = [self._order(order) for order in orders]
        if not orders:
            raise ValueError("There are no orders to plot.")
        if all(not order for order in orders):
            import matplotlib.pyplot as plt

            axes = kwargs.pop("ax", None)
            if axes is None:
                _, axes = plt.subplots(len(orders) + 1, figsize=(4, len(orders) + 1))
            for ax in axes:
                ax.set_axis_off()
            for ax in axes[:-1]:
                ax.text(0.5, 0.5, "Observed wild type", ha="center", va="center")
            return axes
        return cMHN.plot_orders(self, orders=orders, **kwargs)

    def hypercube_flows(self, states):
        """Expected patient traversal counts over all endpoint-compatible histories.

        See :func:`mhn.hypercube.compute_hypercube_flows`.
        """
        from ..hypercube import compute_hypercube_flows

        return compute_hypercube_flows(self, states)

    def plot_hypercube_flows(self, states, **kwargs):
        """Top-to-bottom patient-flow graph with event colors and a right-hand legend.

        See :func:`mhn.hypercube.plot_hypercube_flows` for min_flow, sizing,
        projection, event-color and axes options.
        """
        from ..hypercube import plot_hypercube_flows

        return plot_hypercube_flows(self, states, **kwargs)

    def plot_order_tree(self, orderings=None, states=None, *, data=None, **kwargs):
        """Plot a patient-weighted order tree using the sequenced rows only.

        The max_event_num argument truncates paths while retaining their counts.
        """
        from collections import Counter

        from ..model import cMHN

        if data is not None:
            if states is not None:
                raise ValueError("Provide states or data, not both.")
            states = data
        if orderings is not None and states is not None:
            raise ValueError("Provide orderings or states, not both.")
        if orderings is None:
            if states is None:
                raise ValueError("Provide sequenced states or orderings.")
            self._check_columns(states)
            table = self.most_likely_sequences(states)
            orderings = [tuple(row.order) for row in table.itertuples() for _ in range(row.count)]
        else:
            orderings = [self._order(order) for order in orderings]
        threshold = integer(kwargs.get("min_number_of_occurrence", 3), "min_number_of_occurrence", 1)
        counts = Counter(orderings)
        kept = [order for order in orderings if counts[order] >= threshold]
        if not kept or not any(kept):
            import warnings

            import matplotlib.pyplot as plt

            ax = kwargs.get("ax")
            if ax is None:
                _, ax = plt.subplots()
            ax.set_axis_off()
            if kept:
                ax.scatter([0], [0], s=100, facecolors="white", edgecolors="black")
                ax.text(0, -0.1, f"Observed wild type: {len(kept)}", ha="center", va="top")
            else:
                warnings.warn("No orderings meet the requested occurrence threshold.", UserWarning)
            return ax
        ax = cMHN.plot_order_tree(self, orderings=orderings, **kwargs)
        if counts.get((), 0) >= threshold:
            ax.text(
                0.5, 1.02, f"Observed wild type: {counts[()]}", transform=ax.transAxes, ha="center", va="bottom"
            )
        return ax

    def get_restr_diag(self, state):
        """Diagonal of Q-B on ancestor states (fixed observation rate excluded)."""
        active = np.flatnonzero(self._state(state))
        lq, ld, *_ = self._forward()
        states = [
            sum(1 << int(active[j]) for j in range(len(active)) if mask & (1 << j))
            for mask in range(1 << len(active))
        ]
        return -np.exp(ld[states]) - np.exp(lq[states]).sum(axis=1)

    def __repr__(self):
        return (
            f"dMHN(n_events={self.n_events}, log_delta0={self.log_delta0:.6g}, "
            f"dropout_probability={self.dropout_probability:.6g})"
        )
