"""Reproducible random streams and the bit source.

One master seed drives everything. Each use of randomness gets its own stream,
identified by a name and integer keys, so adding draws in one place never
changes the numbers seen in another.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from adcs.validation import ConfigError, check_int

# Never renumber these: the numbers are part of what a seed means.
_STREAMS = {
    "bits": 0,
    "noise": 1,
    "fading": 2,
    "pilot_bits": 3,
    "pilot_noise": 4,
    "profile": 5,
}


def stream(seed: int, name: str, *key: int) -> np.random.Generator:
    """Return an independent generator for ``(seed, name, *key)``."""
    if name not in _STREAMS:
        raise ConfigError(f"unknown random stream {name!r}")
    spawn_key = (_STREAMS[name], *(int(k) for k in key))
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=spawn_key))


def snr_key(esn0_db: float) -> int:
    """Map an SNR to a non-negative stream key.

    Used by BER sweeps, where points must be independent. Keyed by value, not
    grid position, so a point keeps its result when the grid around it changes.
    """
    return round(esn0_db * 1000) + 100_000


def random_bits(n: int, rng: np.random.Generator) -> NDArray[np.uint8]:
    """Return ``n`` independent, equally likely bits."""
    n = check_int(n, "number of bits", 1)
    return rng.integers(0, 2, size=n, dtype=np.uint8)
