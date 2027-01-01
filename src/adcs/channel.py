"""Channel models: noise, Rayleigh fading and SNR profiles."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from adcs.config import Profile, as_enum
from adcs.validation import check_float, check_int, check_samples

N_PATHS = 64
GRID = 16  # instants per block; straight lines between them are accurate enough


def complex_normal(n: int, rng: np.random.Generator) -> NDArray[np.complex128]:
    """Draw circular complex Gaussians with total variance 1."""
    parts = rng.standard_normal((2, n))
    return (parts[0] + 1j * parts[1]) / np.sqrt(2)


def awgn(x: ArrayLike, n0: float, rng: np.random.Generator) -> NDArray[np.complex128]:
    """Add complex white noise of variance ``n0`` per sample (n0/2 on I and Q).

    The same ``n0`` applies to symbols and to waveform samples, because the
    pulse has unit energy. No samples-per-symbol factor belongs here.
    """
    x = check_samples(x, "channel input")
    n0 = check_float(n0, "noise variance", 0.0, 1e12)
    return x + np.sqrt(n0) * complex_normal(x.size, rng)


def rayleigh_gains(
    n_symbols: int, block_len: int, rng: np.random.Generator
) -> NDArray[np.complex128]:
    """Return one gain per symbol, constant over blocks, with E|h|^2 = 1."""
    n_symbols = check_int(n_symbols, "symbols", 1)
    block_len = check_int(block_len, "fading block (symbols)", 1)
    n_blocks = -(-n_symbols // block_len)
    return np.repeat(complex_normal(n_blocks, rng), block_len)[:n_symbols]


def jakes_gains(
    n_blocks: int, doppler_norm: float, rng: np.random.Generator
) -> NDArray[np.complex128]:
    """Return a Rayleigh gain that moves smoothly within and between blocks.

    Adds ``N_PATHS`` equal waves with random phases and arrival angles (Clarke's
    model). Gains a time t apart then have correlation J0(2*pi*fd*t) and
    E|h|^2 = 1. ``doppler_norm`` is Doppler frequency times block duration.

    Row n holds block n at ``GRID + 1`` evenly spaced instants, both ends
    included. Use :func:`gain_within_block` for the instants in between.
    """
    n_blocks = check_int(n_blocks, "blocks", 1)
    doppler_norm = check_float(doppler_norm, "Doppler x block time", 0.0, 1.0)
    angle, phase = rng.uniform(0, 2 * np.pi, (2, N_PATHS))
    time = np.arange(n_blocks * GRID + 1) / GRID
    h = np.zeros(time.size, dtype=np.complex128)
    for a, p in zip(angle, phase, strict=True):
        h += np.exp(1j * (2 * np.pi * doppler_norm * np.cos(a) * time + p))
    h /= np.sqrt(N_PATHS)
    return h[np.arange(n_blocks)[:, None] * GRID + np.arange(GRID + 1)]


def gain_within_block(track: ArrayLike, n: int) -> NDArray[np.complex128]:
    """Interpolate one row of :func:`jakes_gains` at ``n`` evenly spread instants."""
    track = check_samples(track, "gain track")
    n = check_int(n, "instants", 1)
    return np.interp((np.arange(n) + 0.5) / n * (track.size - 1),
                     np.arange(track.size), track)  # fmt: skip


def snr_profile(
    kind: Profile | str,
    n_blocks: int,
    low_db: float,
    high_db: float,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Return average Es/N0 in dB for each block."""
    kind = as_enum(Profile, kind, "SNR profile")
    n_blocks = check_int(n_blocks, "blocks", 1)
    middle, swing = (low_db + high_db) / 2, (high_db - low_db) / 2
    t = np.linspace(0, 1, n_blocks)
    if kind is Profile.RAMP:
        return low_db + (high_db - low_db) * (1 - np.abs(2 * t - 1))
    if kind is Profile.SINE:
        return middle - swing * np.cos(4 * np.pi * t)
    if kind is Profile.STEPS:
        levels = np.array([0, 0.5, 1, 0.25, 0.75, 0])
        index = np.minimum((t * levels.size).astype(int), levels.size - 1)
        return low_db + (high_db - low_db) * levels[index]
    if kind is Profile.RANDOM_WALK:
        # Steps of 1/20 of the range, reflected at the edges.
        walk = middle + np.cumsum(rng.normal(0, 0.1 * swing, n_blocks))
        if swing == 0:
            return np.full(n_blocks, middle)
        folded = np.mod(walk - low_db, 4 * swing)
        return low_db + np.minimum(folded, 4 * swing - folded)
    return np.full(n_blocks, middle)
