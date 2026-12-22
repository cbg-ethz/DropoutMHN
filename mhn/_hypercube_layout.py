"""Project hypercube vertices onto one plane, using observed counts for balance."""

from __future__ import annotations

from itertools import combinations

import numpy as np

from .dmhn._validation import integer


def event_vertex_weights(counts, bits):
    """w_i = sum_s c_s s_i; unobserved intermediate vertices have weight zero."""
    return np.asarray(counts) @ np.asarray(bits)


def balanced_order(weights):
    """Descending empirical vertex weights, with original event order breaking ties."""
    return np.argsort(-np.asarray(weights, dtype=float), kind="stable")


def _assign(candidates, order):
    """Use the most central slopes for the most common events as a starting point."""
    return _normalize_planes(candidates, order, balance=True)


def validate_layout_seed(value):
    return integer(value, "layout_seed")


def _normalize_planes(candidates, order, *, balance=False):
    """Construct unit directions perpendicular to the mutation-count axis."""
    a = np.atleast_2d(candidates).copy()
    a -= a.mean(axis=1, keepdims=True)
    a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), np.finfo(float).tiny)
    if balance:
        central = np.argsort(np.abs(a), axis=1, kind="stable")
        a[:, order] = np.take_along_axis(a, central, axis=1)
    # Reflection preserves spacing. Put the most common event on the right.
    a *= np.where(a[:, order[0]] < 0, -1.0, 1.0)[:, None]
    return a


def saved_projection(layout, events):
    """Validate a saved mutation-count projection and return its lateral weights."""
    if layout.get("events") != list(events):
        raise ValueError("Saved layout and model mutation names/order differ.")
    n = len(events)
    projection = np.asarray(layout.get("projection"), dtype=float)
    if (
        projection.shape != (2, n)
        or not np.isfinite(projection).all()
        or not np.allclose(projection[1], -np.ones(n) / np.sqrt(n), rtol=0, atol=1e-10)
    ):
        raise ValueError("Invalid hypercube projection in the saved layout.")
    return projection[0]


def supplied_direction(values, n, bits, visible):
    a = np.asarray(values, dtype=float)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError("vertical_weights must be a finite vector of length n_events.")
    a = a - a.mean()
    norm = np.linalg.norm(a)
    if n == 1:
        return np.zeros(1)
    if norm < np.finfo(float).eps:
        raise ValueError("vertical_weights must contain distinct event directions.")
    a /= norm
    if np.min(np.diff(np.sort(a))) < 1e-10:
        raise ValueError("vertical_weights give indistinguishable event angles.")
    x = bits @ a
    layers = bits.sum(axis=1)
    for k in np.unique(layers[visible]):
        ids = visible & (layers == k)
        if ids.sum() > 1 and np.min(np.diff(np.sort(x[ids]))) < 1e-10:
            raise ValueError("The projection gives overlapping vertices. Choose different vertical_weights.")
    return a


def _swap_events(planes, rng):
    """Swap a random pair of event directions for each plane."""
    swapped = planes.copy()
    for row in swapped:
        i, j = rng.choice(len(row), size=2, replace=False)
        row[i], row[j] = row[j], row[i]
    return swapped


def projection_direction(bits, visible, counts, radii, available_points, layout_seed=1729):
    """Choose the horizontal axis of an orthographic projection.

    Minimize the enlargement needed to separate numbered vertices. Break ties
    by centering frequent events, then by maximizing clearance around dots.
    Radii and available canvas dimensions after reserving the legend are in points.
    """
    layout_seed = validate_layout_seed(layout_seed)
    n = bits.shape[1]
    if n == 1:
        return np.zeros(1)
    weights = event_vertex_weights(counts, bits)
    order = balanced_order(weights)
    if n == 2:
        a = np.empty(2)
        a[order] = np.array([1, -1]) / np.sqrt(2)
        return a
    rng = np.random.default_rng(layout_seed)
    base = np.linspace(-1, 1, n)
    raw = np.vstack(
        [
            base + rng.uniform(-0.7 / (n - 1), 0.7 / (n - 1), (768, n)),
            rng.normal(size=(768, n)),
            2.0 ** np.arange(n),
            1.6 ** np.arange(n),
        ]
    )
    balanced = _assign(raw, order)
    # Include alternative event orders alongside the balanced starting planes.
    swapped = _swap_events(balanced, rng)
    twice = _swap_events(swapped[::2], rng)
    candidates = np.vstack(
        [
            balanced,
            _normalize_planes(swapped, order),
            _normalize_planes(twice, order),
            _normalize_planes(raw[768:1536], order),
        ]
    )
    # Eight-event cubes have many subset-sum arrangements. A modest broad
    # search prevents the initial centrality heuristic from fixing the ordering.
    if n >= 6:
        extra_count = 8192 if n <= 8 else 2048
        candidates = np.vstack([candidates, _normalize_planes(rng.normal(size=(extra_count, n)), order)])
    shown = np.flatnonzero(visible)
    layers = bits.sum(axis=1).astype(int)
    obs = counts > 0
    obs_groups = [np.flatnonzero(obs & (layers == k)) for k in range(n + 1)]
    all_groups = [shown[layers[shown] == k] for k in range(n + 1)]
    normweights = weights / max(float(weights.sum()), 1.0)
    yspan = max(float(np.ptp(layers[shown])) / np.sqrt(n), 0.5)
    obs_layers = np.unique(layers[obs])
    diameter = 2 * float(np.max(radii[obs]))
    gap = 1.5

    def metrics(a):
        x = a @ bits.T
        xspan = np.maximum(np.ptp(x[:, shown], axis=1), 0.5)
        ppu = np.minimum(available_points[0] / (1.3 * xspan), available_points[1] / (1.3 * yspan))
        required = np.zeros(len(a))
        if len(obs_layers) > 1:
            # Sufficient cross-layer clearance; exact distances are checked after drawing.
            required = (diameter + gap) / (ppu * np.diff(obs_layers).min() / np.sqrt(n))
        smallest = np.full(len(a), np.inf)
        dot_cost = np.zeros(len(a))
        for ids in obs_groups:
            if len(ids) > 1:
                gaps = np.diff(np.sort(x[:, ids], axis=1), axis=1)
                nearest = gaps.min(axis=1)
                required = np.maximum(required, (diameter + gap) / np.maximum(ppu * nearest, 1e-300))
        for ids in all_groups:
            if len(ids) <= 1:
                continue
            ii = np.argsort(x[:, ids], axis=1, kind="stable")
            xx = np.take_along_axis(x[:, ids], ii, axis=1)
            distances = np.diff(xx, axis=1)
            smallest = np.minimum(smallest, distances.min(axis=1))
            rr = radii[ids][ii]
            deficit = np.maximum(rr[:, :-1] + rr[:, 1:] + 0.7 - distances * ppu[:, None], 0)
            dot_cost += np.sum(deficit**2, axis=1)
        angles = np.arctan2(np.sort(a, axis=1), 1 / np.sqrt(n))
        angle_gap = np.min(np.diff(angles, axis=1), axis=1)
        invalid = (smallest < 1e-10) | (angle_gap < 1e-5)
        # Only the observed vertex counts contribute to centrality.
        center_cost = (a @ normweights) ** 2 + np.square(a) @ normweights
        primary = np.maximum(1.0, required)
        primary[invalid] = np.inf
        return primary, center_cost, dot_cost, -np.minimum(smallest, 1)

    def rank(planes):
        # Bound temporary memory for larger (but still exact) hypercubes.
        batch_size = max(1, int(4_000_000 // len(bits)))
        results = [metrics(planes[start : start + batch_size]) for start in range(0, len(planes), batch_size)]
        primary, center, dots, separation = [np.concatenate([r[i] for r in results]) for i in range(4)]
        return np.lexsort((np.arange(len(planes)), separation, dots, center, primary)), primary

    indices, primary = rank(candidates)
    if not np.isfinite(primary[indices[0]]):
        raise ValueError("Could not find a layout with distinct vertices.")
    best = candidates[indices[: 64 if n <= 8 else 16]].copy()

    def refine(planes, count):
        improved = [_refine_plane(a, bits, visible, counts, order) for a in planes]
        pool = np.vstack([planes] + [a for a in improved if a is not None])
        indices, _ = rank(pool)
        return pool[indices[:count]]

    best = refine(best, 4)
    # Search nearby planes and all pairwise event swaps.
    for jitter in (0.08, 0.025, 0.008):
        extra = np.vstack([a + rng.normal(0, jitter, (128, n)) for a in best])
        permutations = []
        for a in best:
            for i, j in combinations(range(n), 2):
                b = a.copy()
                b[i], b[j] = b[j], b[i]
                permutations.append(b)
        pool = np.vstack(
            [
                best,
                _normalize_planes(extra, order),
                _assign(extra[::4], order),
                _normalize_planes(np.asarray(permutations), order),
            ]
        )
        indices, _ = rank(pool)
        best = pool[indices[:4]]
    return refine(best, 1)[0]


def _refine_plane(a, bits, visible, counts, order):
    """Optimize the plane while preserving vertex order within each layer."""
    from scipy.optimize import minimize

    n = len(a)
    layers = bits.sum(axis=1)
    x = bits @ a
    rows, bounds = [], []
    for k in range(n + 1):
        # Numbered circles need more space than intermediate dots.
        for mask, gap in ((counts > 0, 1.0), (visible, 0.01)):
            layer = np.flatnonzero(mask & (layers == k))
            ids = layer[np.argsort(x[layer], kind="stable")]
            rows.extend(np.diff(bits[ids], axis=0))
            bounds.extend([gap] * (len(ids) - 1))
    # Keep event angles distinct within this ordering.
    by_angle = np.argsort(a, kind="stable")
    unit = np.eye(n)
    rows.extend(unit[by_angle[1:]] - unit[by_angle[:-1]])
    bounds.extend([0.01] * (n - 1))
    D = np.asarray(rows)
    r = np.asarray(bounds) * 0.02
    before = D @ a
    if np.min(before) <= 1e-12:
        return None
    start = a * max(r / before)
    result = minimize(
        lambda u: 0.5 * (u @ u),
        start,
        jac=lambda u: u,
        method="SLSQP",
        constraints=[
            {"type": "ineq", "fun": lambda u: D @ u - r, "jac": lambda u: D},
            {"type": "eq", "fun": lambda u: u.sum(), "jac": lambda u: np.ones(n)},
        ],
        options={"maxiter": 100, "ftol": 1e-10},
    )
    if not result.success or not np.isfinite(result.x).all() or np.min(D @ result.x - r) < -1e-7:
        return None
    u = result.x - result.x.mean()
    norm = np.linalg.norm(u)
    if norm < 1e-10:
        return None
    return _normalize_planes((u / norm)[None, :], order)[0]


def marker_spacing(coordinates, visible, counts, diameter, dot_size, ax, points_to_pixels=None):
    """Measure rendered marker spacing in points, including after a resize.

    Only overlaps between numbered circles trigger warnings or enlargement.
    """
    if points_to_pixels is None:
        points_to_pixels = ax.figure.dpi / 72
    screen = ax.transData.transform(coordinates) / points_to_pixels
    obs_ids = np.flatnonzero(counts > 0)
    pairs = []
    overlap_count = 0
    minimum = np.inf
    scale = 1.0
    diameters = np.asarray(diameter, dtype=float)
    if diameters.ndim == 0:
        diameters = np.full(len(counts), float(diameters))
    elif diameters.shape != (len(counts),):
        raise ValueError("diameter must be a scalar or a length-n_states array.")
    # Include the outside half-stroke on both markers.
    expanded = diameters + 0.7
    for j, s in enumerate(obs_ids[:-1]):
        other = obs_ids[j + 1 :]
        dist = np.linalg.norm(screen[other] - screen[s], axis=1)
        required = 0.5 * (expanded[s] + expanded[other])
        clearance = dist - required
        minimum = min(minimum, float(clearance.min()))
        scale = max(scale, float(np.max((required + 1.5) / np.maximum(dist, 1e-300))))
        hit = other[clearance < -1e-7]
        overlap_count += len(hit)
        pairs.extend([[int(s), int(t)] for t in hit[: max(0, 50 - len(pairs))]])
    dot_ids = np.flatnonzero(visible & (counts == 0))
    dot_hits = 0
    if len(dot_ids):
        dot_diameter = np.sqrt(dot_size)
        for s in obs_ids:
            required_dot = 0.5 * (expanded[s] + dot_diameter)
            dot_hits += int(
                np.count_nonzero(np.linalg.norm(screen[dot_ids] - screen[s], axis=1) < required_dot - 1e-7)
            )
    # The transform should be a similarity, not independent x/y stretching.
    unit = ax.transData.transform([[0, 0], [1, 0], [0, 1]])
    lengths = np.linalg.norm(unit[1:] - unit[0], axis=1)
    exact_screen = ax.get_xscale() == ax.get_yscale() == "linear" and np.isclose(
        lengths[0], lengths[1], rtol=1e-8, atol=1e-10
    )
    return {
        "numbered_vertex_overlap_count": int(overlap_count),
        "numbered_vertex_overlap_pairs": pairs,
        "overlap_pair_list_truncated": overlap_count > len(pairs),
        "minimum_numbered_vertex_clearance_points": float(minimum) if np.isfinite(minimum) else None,
        "circle_dot_overlap_count": dot_hits,
        "suggested_uniform_enlargement": float(min(scale, 1e6)),
        "screen_preserves_orthographic_aspect": bool(exact_screen),
    }
