"""Closed-form bit and symbol error rates, and their inverse.

All SNRs are Es/N0. For Rayleigh they are averages over the fading, with a new
independent gain per symbol (or any block length, once averaged). The 16-QAM
expressions are exact, not the nearest-neighbour approximation.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq
from scipy.special import erfc

from adcs.config import ChannelType, Modulation, as_enum
from adcs.validation import ConfigError, check_float

# BER = sum of weight * Q(sqrt(c * SNR)) over the (weight, c) pairs.
_BER_TERMS = {
    Modulation.BPSK: ((1.0, 2.0),),
    Modulation.QPSK: ((1.0, 1.0),),
    Modulation.QAM16: ((3 / 4, 1 / 5), (2 / 4, 9 / 5), (-1 / 4, 25 / 5)),
}


def _mean_q(c: float, snr: NDArray, channel: ChannelType) -> NDArray:
    """Q(sqrt(c*snr)) in AWGN, or its average over Rayleigh fading."""
    if channel is ChannelType.AWGN:
        return 0.5 * erfc(np.sqrt(c * snr / 2))
    mu = np.sqrt(c * snr / (2 + c * snr))
    # Equals (1 - mu)/2, written without the cancellation at high SNR.
    return 1 / ((2 + c * snr) * (1 + mu))


def _mean_q_squared(c: float, snr: NDArray, channel: ChannelType) -> NDArray:
    """Q^2(sqrt(c*snr)) in AWGN, or its average over Rayleigh fading."""
    if channel is ChannelType.AWGN:
        return _mean_q(c, snr, channel) ** 2
    mu = np.sqrt(c * snr / (2 + c * snr))
    return 0.25 * (1 - mu * (4 / np.pi) * np.arctan2(1, mu))


def _prepare(scheme, channel, esn0_db):
    db = np.asarray(esn0_db, dtype=float)
    if not np.all(np.isfinite(db)):
        raise ConfigError("Es/N0 (dB) must be finite")
    return (
        as_enum(Modulation, scheme, "scheme"),
        as_enum(ChannelType, channel, "channel"),
        10 ** (db / 10),
    )


def ber(scheme: Modulation | str, channel: ChannelType | str, esn0_db: ArrayLike):
    """Return the theoretical bit error rate."""
    scheme, channel, snr = _prepare(scheme, channel, esn0_db)
    return sum(w * _mean_q(c, snr, channel) for w, c in _BER_TERMS[scheme])


def ser(scheme: Modulation | str, channel: ChannelType | str, esn0_db: ArrayLike):
    """Return the theoretical symbol error rate.

    With per-axis error P, a two-axis symbol fails with 1 - (1-P)^2. P is
    Q for QPSK and 1.5*Q for 16-QAM.
    """
    scheme, channel, snr = _prepare(scheme, channel, esn0_db)
    if scheme is Modulation.BPSK:
        return _mean_q(2.0, snr, channel)
    a, c = (1.0, 1.0) if scheme is Modulation.QPSK else (1.5, 1 / 5)
    return 2 * a * _mean_q(c, snr, channel) - a**2 * _mean_q_squared(c, snr, channel)


def required_esn0_db(
    scheme: Modulation | str, channel: ChannelType | str, target_ber: float
) -> float:
    """Return the Es/N0 in dB at which the BER equals ``target_ber``."""
    target = check_float(target_ber, "target BER", 1e-9, 0.3)
    return float(
        brentq(lambda db: ber(scheme, channel, db) - target, -30, 110, xtol=1e-10)
    )
