"""Small posterior samples for testing rendering independently of MALA."""

import numpy as np

from mhn.dmhn import Posterior


def animation_data(n=3, chains=2, draws=12):
    rng = np.random.default_rng(246)
    samples = rng.normal(0, 1.1, (chains, draws, n * (n + 1) + 1))
    posterior = Posterior(
        samples,
        np.zeros((chains, draws)),
        [f"M{i}" for i in range(n)],
        {"untouched": {"warmup": 10, "rng": [1, 2, 3]}},
    )
    bits = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(np.int32)
    data = np.repeat(bits, 1 + np.arange(1 << n) % 4, axis=0)
    return posterior, data
