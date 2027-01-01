"""Matched filtering, sampling, equalisation and channel estimation."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import fftconvolve

from adcs.validation import (
    ConfigError,
    check_int,
    check_same_length,
    check_samples,
)

#: Floor on |h|^2, so a zero gain gives a wrong decision, not a NaN.
MIN_GAIN_POWER = 1e-12


def matched_filter(r: ArrayLike, taps: ArrayLike) -> NDArray:
    """Filter with the time-reversed conjugate pulse (full convolution)."""
    r, taps = check_samples(r, "received waveform"), check_samples(taps, "taps")
    return fftconvolve(r, np.conj(taps[::-1]))


def matched_filter_and_sample(
    r: ArrayLike, taps: ArrayLike, sps: int, n_symbols: int
) -> NDArray:
    """Return one sample per symbol at the pulse peak.

    The transmit and receive filters each delay by (len(taps) - 1)/2 samples,
    so symbol n sits at sample len(taps) - 1 + n*sps. Timing is assumed known.
    """
    sps = check_int(sps, "samples per symbol", 1)
    n_symbols = check_int(n_symbols, "symbols", 1)
    first = np.size(taps) - 1
    filtered = matched_filter(r, taps)
    if first + (n_symbols - 1) * sps >= filtered.size:
        raise ConfigError(f"received waveform is too short for {n_symbols} symbols")
    return filtered[first::sps][:n_symbols]


def equalise(y: ArrayLike, h: ArrayLike | complex) -> NDArray:
    """Undo the channel gain with one complex tap, conj(h)/|h|^2.

    This restores position, not SNR: noise grows by 1/|h|^2 in a fade.
    """
    y = check_samples(y, "received symbols")
    h = check_samples(np.atleast_1d(h), "channel gain")
    if h.size != 1:
        check_same_length(y, h, "received symbols and channel gain")
    return y * np.conj(h) / np.maximum(np.abs(h) ** 2, MIN_GAIN_POWER)


def estimate_channel(y_pilot: ArrayLike, pilots: ArrayLike) -> tuple[complex, float]:
    """Estimate gain and noise variance from known pilot symbols.

    Least squares gives the gain. The residual gives the noise variance, with
    one degree of freedom used up by the gain.
    """
    y = check_samples(y_pilot, "received pilots")
    p = check_samples(pilots, "pilots")
    check_same_length(y, p, "received pilots and pilots")
    if y.size < 2:
        raise ConfigError("channel estimation needs at least 2 pilots")
    h_hat = np.vdot(p, y) / np.vdot(p, p).real
    n0_hat = np.sum(np.abs(y - h_hat * p) ** 2) / (y.size - 1)
    return complex(h_hat), float(n0_hat)
