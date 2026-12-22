"""Input validation for dMHN fitting and posterior inference."""

from numbers import Integral

import numpy as np
import pandas as pd

MAX_EVENTS = 16


class ConstantColumnError(ValueError):
    """A mutation is absent or present in every row of the training set."""

    def __init__(self, columns, values, context="Training data", fold=None):
        self.columns, self.values, self.fold = tuple(columns), tuple(values), fold
        detail = ", ".join(f"{c!r} (all {int(v)})" for c, v in zip(columns, values))
        super().__init__(
            f"{context} has constant mutation columns: {detail}. "
            "Fitting the unpenalized log base rates requires both 0 and 1 in each column."
        )


def integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an exact integer >= {minimum}.")
    return int(value)


def positive(value, name, zero=False):
    value = float(value)
    if not np.isfinite(value) or (value < 0 if zero else value <= 0):
        raise ValueError(f"{name} must be finite and {'nonnegative' if zero else 'positive'}.")
    return value


def names(events, n):
    if events is None:
        return [f"Event {i + 1}" for i in range(n)]
    events = list(events)
    if len(events) != n or len(set(events)) != n or any(not isinstance(s, str) or not s for s in events):
        raise ValueError("Mutation names must be unique, nonempty strings, one per column.")
    if "Dropout" in events or "Observation" in events:
        raise ValueError("'Dropout' and 'Observation' are reserved terminal-outcome names.")
    return events


def check_columns(data, events):
    """Prevent a DataFrame from silently changing the event order."""
    if isinstance(data, pd.DataFrame) and list(data.columns) != events:
        raise ValueError("DataFrame mutation names/order differ from the model. Align columns before use.")


def binary(data, *, n=None, empty=False):
    events = list(data.columns) if isinstance(data, pd.DataFrame) else None
    x = np.asarray(data)
    if x.ndim != 2 or not 1 <= x.shape[1] <= MAX_EVENTS:
        raise ValueError(f"Expected a matrix with 1 to {MAX_EVENTS} mutation columns.")
    if not empty and not len(x):
        raise ValueError("At least one sequenced patient is required.")
    if n is not None and x.shape[1] != n:
        raise ValueError(f"Expected {n} mutation columns, received {x.shape[1]}.")
    if x.dtype.kind not in "buif" or not np.all((x == 0) | (x == 1)):
        raise ValueError("Mutation entries must be numeric 0/1 or booleans, without missing values.")
    return np.array(x, dtype=np.int32, order="C", copy=True), names(events, x.shape[1])


def support(x, events, *, context="Training data", fold=None):
    sums = x.sum(axis=0)
    bad = np.flatnonzero((sums == 0) | (sums == len(x)))
    if len(bad):
        raise ConstantColumnError([events[i] for i in bad], [int(sums[i] > 0) for i in bad], context, fold)


def parameters(matrix, delta0):
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] + 1 or not 1 <= matrix.shape[1] <= MAX_EVENTS:
        raise ValueError("log_theta must have shape (n + 1, n) with dropout effects in its last row.")
    if not np.all(np.isfinite(matrix)) or not np.isfinite(delta0):
        raise ValueError("All log parameters must be finite.")
    return matrix.copy(), float(delta0)
