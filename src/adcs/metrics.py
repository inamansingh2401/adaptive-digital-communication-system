"""Error rates, data rates and unit conversions."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from adcs.validation import (
    ConfigError,
    check_bits,
    check_float,
    check_int,
    check_same_length,
    check_samples,
)


def db_to_linear(db: ArrayLike):
    return 10 ** (np.asarray(db, dtype=float) / 10)


def esn0_to_ebn0_db(esn0_db: ArrayLike, bits_per_symbol: int):
    """Eb/N0 = Es/N0 - 10*log10(k), since each symbol's energy serves k bits."""
    return np.asarray(esn0_db, dtype=float) - 10 * np.log10(bits_per_symbol)


def _errors(tx: ArrayLike, rx: ArrayLike) -> NDArray[np.bool_]:
    tx, rx = check_bits(tx, "sent bits"), check_bits(rx, "received bits")
    check_same_length(tx, rx, "sent and received bits")
    return tx != rx


def errors_per_group(tx: ArrayLike, rx: ArrayLike, size: int) -> NDArray[np.int64]:
    """Count bit errors in consecutive groups (symbols or packets)."""
    wrong = _errors(tx, rx)
    size = check_int(size, "group size", 1)
    if wrong.size % size:
        raise ConfigError(f"bit count {wrong.size} is not a multiple of {size}")
    return wrong.reshape(-1, size).sum(axis=1)


def bit_errors(tx: ArrayLike, rx: ArrayLike) -> tuple[int, float]:
    """Return (error count, bit error rate)."""
    wrong = _errors(tx, rx)
    return int(wrong.sum()), float(wrong.mean())


def symbol_errors(tx: ArrayLike, rx: ArrayLike, k: int) -> tuple[int, float]:
    """Return (error count, symbol error rate) for k bits per symbol."""
    wrong = errors_per_group(tx, rx, k) > 0
    return int(wrong.sum()), float(wrong.mean())


def wilson_interval(errors: float, n: float, z: float = 1.959964) -> tuple:
    """Return the Wilson score interval for an error rate (95% by default).

    Unlike p +- z*sigma it stays inside [0, 1] and gives a useful upper bound
    when no errors were seen. Fractional counts are allowed, for an effective
    sample size.
    """
    if n <= 0 or not 0 <= errors <= n:
        raise ConfigError(f"need 0 <= errors <= n and n > 0, got {errors} of {n}")
    p = errors / n
    scale = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / scale
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / scale
    low = 0.0 if errors == 0 else max(0.0, centre - half)
    high = 1.0 if errors == n else min(1.0, centre + half)
    return float(low), float(high)


def packets_ok(tx: ArrayLike, rx: ArrayLike, packet_bits: int) -> tuple[int, int]:
    """Return (error-free packets, whole packets). Leftover bits are ignored."""
    wrong = _errors(tx, rx)
    size = check_int(packet_bits, "packet length (bits)", 1, wrong.size)
    packets = wrong[: wrong.size // size * size].reshape(-1, size)
    return int(np.sum(~packets.any(axis=1))), len(packets)


def goodput_bps(n_ok: int, packet_bits: int, airtime_s: float) -> float:
    """Bits in error-free packets per second of airtime, pilots included.

    This is the throughput a user receives without error correction. Counting
    every correct bit instead would credit a receiver that only guesses with
    half the bit rate, which can exceed the channel capacity.
    """
    return n_ok * packet_bits / check_float(airtime_s, "airtime (s)", 1e-15, 1e15)


def spectral_efficiency(rate_bps: float, symbol_rate_hz: float, rolloff: float):
    """Rate divided by the occupied bandwidth Rs*(1 + roll-off), in bit/s/Hz."""
    return rate_bps / (symbol_rate_hz * (1 + rolloff))


def evm_rms(z: ArrayLike, reference: ArrayLike) -> float:
    """RMS error vector magnitude as a fraction of the reference RMS."""
    z, ref = check_samples(z, "symbols"), check_samples(reference, "reference")
    check_same_length(z, ref, "symbols and reference")
    return float(np.sqrt(np.mean(np.abs(z - ref) ** 2) / np.mean(np.abs(ref) ** 2)))
