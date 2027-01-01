"""Data behind the eye diagram and the spectrum plot."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import freqz, welch

from adcs.validation import ConfigError, check_float, check_int, check_samples


def eye_traces(x: ArrayLike, sps: int, offset: int, n_traces: int) -> NDArray:
    """Cut a waveform into overlapping windows two symbols long.

    ``offset`` is the sample of one symbol instant. Every window is centred on
    a symbol instant, so the eye opens in the middle. Returns shape
    (n_traces, 2*sps + 1), with fewer rows if the waveform is short.
    """
    x = check_samples(x, "waveform")
    sps = check_int(sps, "samples per symbol", 2)
    offset = check_int(offset, "offset", sps)
    n_traces = check_int(n_traces, "traces", 1)
    available = (x.size - 1 - sps - offset) // sps + 1
    if available < 1:
        raise ConfigError("waveform is too short for an eye diagram")
    centres = offset + sps * np.arange(min(n_traces, available))
    return x[centres[:, None] + np.arange(-sps, sps + 1)]


def psd_welch(x: ArrayLike, fs_hz: float) -> tuple[NDArray, NDArray]:
    """Estimate the two-sided power spectral density.

    Returns (frequency in Hz, density in dB/Hz). Integrating the density gives
    the mean power of ``x``.
    """
    x = check_samples(x, "waveform")
    fs_hz = check_float(fs_hz, "sample rate (Hz)", 1e-3, 1e15)
    freq, density = welch(
        x, fs_hz, nperseg=min(1024, x.size), return_onesided=False, detrend=False
    )
    density = np.fft.fftshift(density)
    return np.fft.fftshift(freq), 10 * np.log10(np.maximum(density, 1e-300))


def theoretical_psd(
    taps: ArrayLike, sps: int, freq_hz: ArrayLike, fs_hz: float, n0: float = 0.0
) -> NDArray:
    """PSD in dB/Hz of unit-energy random symbols shaped by ``taps``, plus noise.

    For uncorrelated symbols the density is |G(f)|^2 / sps per sample. White
    noise of variance ``n0`` adds a flat n0.
    """
    taps = check_samples(taps, "taps")
    _, response = freqz(taps, worN=np.asarray(freq_hz, dtype=float), fs=fs_hz)
    density = (np.abs(response) ** 2 / sps + n0) / fs_hz
    return 10 * np.log10(np.maximum(density, 1e-300))
