"""Root raised cosine (RRC) pulse and transmit pulse shaping."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import upfirdn

from adcs.validation import ConfigError, check_float, check_int, check_samples

MAX_SPAN = 128  # symbols
MAX_ISI_DB = -50.0


def rrc_taps(rolloff: float, sps: int, span: int) -> NDArray[np.float64]:
    """Return unit-energy RRC filter taps.

    Args:
        rolloff: Excess bandwidth, above 0 and at most 1.
        sps: Samples per symbol.
        span: Filter length in symbols. ``span * sps`` must be even so that
            the filter has a centre tap.

    Returns:
        ``span * sps + 1`` symmetric taps with ``sum(taps**2) == 1``.
    """
    rolloff = check_float(rolloff, "roll-off", 0.01, 1.0)
    sps = check_int(sps, "samples per symbol", 2)
    span = check_int(span, "filter length (symbols)", 1)
    if span * sps % 2:
        raise ConfigError("span * sps must be even so the filter has a centre tap")

    half = span * sps // 2
    t = np.arange(-half, half + 1) / sps  # time in symbol periods

    # The general formula is 0/0 at t = 0 and |t| = 1/(4*rolloff).
    centre = t == 0
    edge = np.isclose(np.abs(t), 1 / (4 * rolloff), rtol=0, atol=1e-9)
    regular = ~(centre | edge)
    x = t[regular]
    taps = np.empty_like(t)
    taps[regular] = (
        np.sin(np.pi * x * (1 - rolloff))
        + 4 * rolloff * x * np.cos(np.pi * x * (1 + rolloff))
    ) / (np.pi * x * (1 - (4 * rolloff * x) ** 2))
    taps[centre] = 1 - rolloff + 4 * rolloff / np.pi
    angle = np.pi / (4 * rolloff)
    taps[edge] = (rolloff / np.sqrt(2)) * (
        (1 + 2 / np.pi) * np.sin(angle) + (1 - 2 / np.pi) * np.cos(angle)
    )
    return taps / np.sqrt(np.sum(taps**2))


def isi_db(taps: ArrayLike, sps: int) -> float:
    """Return the power of intersymbol interference after the matched filter.

    Relative to the wanted sample, in dB. An endless RRC pulse would have none;
    cutting it to a finite length leaves some.
    """
    taps = check_samples(taps, "taps")
    at_symbols = np.convolve(taps, taps[::-1])[(taps.size - 1) % sps :: sps]
    peak = np.max(np.abs(at_symbols)) ** 2
    return float(10 * np.log10((np.sum(np.abs(at_symbols) ** 2) - peak) / peak))


@lru_cache(maxsize=256)
def shortest_span(rolloff: float) -> int:
    """Return the shortest filter length, in symbols, with ISI below -50 dB.

    A small roll-off gives a pulse that dies out slowly, so it needs a longer
    filter. At -50 dB the interference is far below the noise wherever the
    simulator produces bit errors.
    """
    for span in range(16, MAX_SPAN + 1, 2):
        if isi_db(rrc_taps(rolloff, 4, span), 4) < MAX_ISI_DB:
            return span
    raise ConfigError(f"no filter up to {MAX_SPAN} symbols suits roll-off {rolloff}")


def shape(symbols: ArrayLike, taps: ArrayLike, sps: int) -> NDArray:
    """Turn symbols into a baseband waveform with ``sps`` samples per symbol.

    Inserts ``sps - 1`` zeros after every symbol and convolves with ``taps``.
    The output has ``len(symbols)*sps + len(taps) - 1`` samples and symbol n
    peaks at sample ``n*sps + (len(taps) - 1)//2``.
    """
    sps = check_int(sps, "samples per symbol", 2)
    symbols = check_samples(symbols, "symbols")
    taps = check_samples(taps, "taps")
    return np.pad(upfirdn(taps, symbols, up=sps), (0, sps - 1))


def to_passband(waveform: ArrayLike, fc_hz: float, fs_hz: float) -> NDArray[np.float64]:
    """Mix a complex baseband waveform onto a carrier, for display only.

    Returns sqrt(2)*Re(x(t)*exp(j*2*pi*fc*t)), which keeps the mean power.
    """
    waveform = check_samples(waveform, "waveform")
    fs_hz = check_float(fs_hz, "sample rate (Hz)", 1e-3, 1e15)
    fc_hz = check_float(fc_hz, "carrier frequency (Hz)", 0.0, fs_hz / 2)
    t = np.arange(waveform.size) / fs_hz
    return np.sqrt(2) * np.real(waveform * np.exp(2j * np.pi * fc_hz * t))
