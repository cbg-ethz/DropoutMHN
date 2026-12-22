"""Batched log-domain edge flows for hypercube animations.

The recurrence follows mhn.hypercube.compute_hypercube_flows. Batching bounds
working memory while averaging over the full posterior sample.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from ..hypercube import HypercubeFlows, _readonly

# Reserve a separate budget for the selected frames and each processing batch.
_MAX_SELECTED_BYTES = 256 * 1024**2
_BATCH_WORK_BYTES = 64 * 1024**2


@dataclass(frozen=True)
class FlowSamples:
    """Flow rows follow draw selection order until the display tour is applied."""

    graph: HypercubeFlows
    relevant_ids: np.ndarray
    selected_log_flows: np.ndarray
    mean_log_flows: np.ndarray
    mean_draw_count: int
    total_transitions: int
    source_samples_sha256: str
    max_conservation_error: float

    @property
    def selected_flows(self):
        return np.exp(self.selected_log_flows)

    @property
    def mean_flows(self):
        return np.exp(self.mean_log_flows)


def log_flow_batch(vectors, graph):
    """Return (batch, cube_edge) log expected traversal counts.

    The input has full packed dMHN log parameters, including each log_delta0.
    Prefix probabilities include observation and dropout losses. At a reached
    target t the probability of its predecessor s is proportional to
    P(reach s) q_i(s)/a(s). Descending through the DAG distributes patient mass
    over all compatible histories. No rates or probabilities are clipped.
    """
    vectors = np.asarray(vectors, dtype=float)
    n, size = graph.n_events, len(graph.counts)
    if vectors.ndim != 2 or vectors.shape[1] != n * (n + 1) + 1 or not len(vectors):
        raise ValueError("A nonempty batch of full packed dMHN parameters is required.")
    if not np.isfinite(vectors).all():
        raise ValueError("Posterior log parameters must be finite.")
    batch = len(vectors)
    bits = ((np.arange(size)[:, None] >> np.arange(n)) & 1).astype(float)
    matrices = vectors[:, :-1].reshape(batch, n + 1, n)
    # Include all possible outgoing mutation hazards, even outside the empirical
    # ancestor graph. Zeroing those losses would give the wrong conditional flows.
    with np.errstate(over="ignore", invalid="ignore"):
        lq = np.einsum("bij,sj->bsi", matrices[:, :n], bits, optimize=False)
        lq += np.diagonal(matrices[:, :n], axis1=1, axis2=2)[:, None, :]
        lq[:, bits.astype(bool)] = -np.inf
        ld = np.einsum("bj,sj->bs", matrices[:, n], bits, optimize=False)
        ld += vectors[:, -1, None]
        la = np.logaddexp(np.logaddexp(0.0, ld), np.logaddexp.reduce(lq, axis=2))
    if not np.isfinite(la).all():
        raise FloatingPointError("Nonfinite exit hazards in a posterior draw; parameters were not clipped.")

    lr = np.full((batch, size), -np.inf)
    lr[:, 0] = 0.0
    pred = np.empty((batch, len(graph.source)))
    for t in range(1, size):
        lo, hi = graph._offsets[t : t + 2]
        parents, event = graph.source[lo:hi], graph.event[lo:hi]
        terms = lr[:, parents] + lq[:, parents, event] - la[:, parents]
        normalizer = np.logaddexp.reduce(terms, axis=1)
        lr[:, t] = normalizer
        pred[:, lo:hi] = terms - normalizer[:, None]
    if not np.isfinite(lr).all() or not np.isfinite(pred).all():
        raise FloatingPointError("Nonfinite conditional prefix probabilities in a posterior draw.")
    del lq, la, ld, lr

    mass = np.full((batch, size), -np.inf)
    positive = graph.counts > 0
    mass[:, positive] = np.log(graph.counts[positive])
    # Each predecessor probability is used once in reverse order. Reuse its
    # storage for the corresponding log flow to save a full batch of edges.
    flows = pred
    for t in range(size - 1, 0, -1):
        lo, hi = graph._offsets[t : t + 2]
        flows[:, lo:hi] += mass[:, t, None]
        parents = graph.source[lo:hi]  # all distinct within a target state
        mass[:, parents] = np.logaddexp(mass[:, parents], flows[:, lo:hi])
    return flows


def collect_flow_samples(samples, selected, graph, *, progress=None, batch_size=None):
    """Selected animation flows plus the mean over every retained draw index.

    Compute the arithmetic mean of F(beta) in log space, including tiny edges
    and repeated draws. Averaging the parameters would change the flows.
    """
    flat = np.asarray(samples).reshape(-1, samples.shape[-1])
    selected = np.asarray(selected, dtype=np.int64)
    if selected.ndim != 1 or len(np.unique(selected)) != len(selected):
        raise ValueError("Selected draw indices must be a unique one-dimensional array.")
    if not len(selected) or np.any(selected < 0) or np.any(selected >= len(flat)):
        raise ValueError("Selected posterior draw index is out of range.")
    ids = np.flatnonzero(graph.relevant)
    total = sum(int(c) * s.bit_count() for s, c in enumerate(graph.counts))
    if not total:
        raise ValueError(
            "All sequenced patients are wild type: there are no mutation-edge flows "
            "to normalize for Hellinger distance. Use the static hypercube plot."
        )
    # Stored flows, square-root features, plus a working copy for tour/rendering.
    if len(selected) * len(ids) * 8 * 4 > _MAX_SELECTED_BYTES:
        raise ValueError(
            "The selected edge-flow animation exceeds its 256 MiB working-array limit. "
            "Reduce fps or duration; no edges or posterior draws were discarded."
        )
    if batch_size is None:
        per_draw = 8 * (len(graph.counts) * (graph.n_events + 5) + 3 * len(graph.source))
        batch_size = max(1, min(512, _BATCH_WORK_BYTES // max(1, per_draw)))
    if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    selected_logs = np.empty((len(selected), len(ids)))
    mean_log_sum = np.full(len(ids), -np.inf)
    log_total = np.log(total)
    maximum_error = 0.0
    hasher = hashlib.sha256()
    for start in range(0, len(flat), batch_size):
        stop = min(start + batch_size, len(flat))
        vectors = np.asarray(flat[start:stop], dtype=float, order="C")
        hasher.update(vectors.astype("<f8", copy=False).tobytes())
        logs = log_flow_batch(vectors, graph)[:, ids]
        # Structural support depends on data, not floating-point exponentiation.
        if not np.isfinite(logs).all():
            raise FloatingPointError("A structurally relevant edge has a nonfinite log flow.")
        mass_error = float(np.max(np.abs(np.expm1(logsumexp(logs, axis=1) - log_total))))
        maximum_error = max(maximum_error, mass_error)
        if mass_error > 1e-8:
            raise FloatingPointError("Posterior edge flows failed transition-mass conservation.")
        mean_log_sum = np.logaddexp(mean_log_sum, logsumexp(logs, axis=0))
        positions = np.flatnonzero((selected >= start) & (selected < stop))
        selected_logs[positions] = logs[selected[positions] - start]
        if progress is not None:
            progress(stop, len(flat))
    return FlowSamples(
        graph,
        _readonly(ids),
        _readonly(selected_logs),
        _readonly(mean_log_sum - np.log(len(flat))),
        len(flat),
        total,
        hasher.hexdigest(),
        maximum_error,
    )


def hellinger_features(log_flows, total_transitions):
    """Euclidean distance between rows equals Hellinger on normalized flows.

    Phi_m,e = sqrt(F_m,e / T) / sqrt(2), T = sum_y c_y |y|.
    Take square roots before exponentiation to retain tiny edge contributions
    whose raw flows would underflow.
    """
    if total_transitions <= 0 or not np.isfinite(total_transitions):
        raise ValueError("Hellinger normalization requires positive total mutation flow.")
    logs = np.asarray(log_flows, dtype=float)
    if logs.ndim != 2 or not logs.shape[1] or np.isnan(logs).any() or np.isposinf(logs).any():
        raise ValueError("Expected a two-dimensional array of finite or -inf log flows.")
    features = np.exp(0.5 * (logs - np.log(total_transitions) - np.log(2.0)))
    if not np.allclose(2.0 * np.sum(features**2, axis=1), 1.0, rtol=1e-8, atol=0):
        raise ValueError("The edge flows do not sum to the specified total mutation count.")
    return features
