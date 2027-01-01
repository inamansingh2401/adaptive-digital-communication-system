"""Immutable result containers passed from simulation to visualization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from adcs.config import AdaptiveConfig, ChannelType, LinkConfig, Modulation


@dataclass(frozen=True, eq=False)
class LinkResult:
    """Every signal in one link run.

    The waveforms, ``taps`` and ``mf_waveform`` are None in the symbol path.
    ``h`` has one value per symbol there and a single value in the waveform path.
    """

    config: LinkConfig
    tx_bits: NDArray[np.uint8]
    rx_bits: NDArray[np.uint8]
    tx_symbols: NDArray[np.complex128]
    rx_symbols: NDArray[np.complex128]
    eq_symbols: NDArray[np.complex128]
    h: NDArray[np.complex128]
    n0: float
    taps: NDArray[np.float64] | None = None
    tx_waveform: NDArray[np.complex128] | None = None
    rx_waveform: NDArray[np.complex128] | None = None
    mf_waveform: NDArray[np.complex128] | None = None


@dataclass(frozen=True, eq=False)
class BerCurve:
    """Simulated and theoretical error rates over a range of SNR."""

    scheme: Modulation
    channel: ChannelType
    esn0_db: NDArray[np.float64]
    ber: NDArray[np.float64]
    ser: NDArray[np.float64]
    ci_low: NDArray[np.float64]
    ci_high: NDArray[np.float64]
    n_bits: NDArray[np.int64]
    n_errors: NDArray[np.int64]
    theory_ber: NDArray[np.float64]
    theory_ser: NDArray[np.float64]
    packet_success: NDArray[np.float64]

    def goodput_bps(self, symbol_rate_hz: float) -> NDArray[np.float64]:
        """Bit rate carried by packets that arrived without an error."""
        return self.scheme.bits_per_symbol * symbol_rate_hz * self.packet_success


@dataclass(frozen=True, eq=False)
class AdaptiveTrace:
    """Block-by-block history of an adaptive or fixed-scheme run.

    ``expected_ber`` is the theoretical BER of the chosen scheme at the block's
    true SNR, for a receiver that knows the gain. ``target_met`` says whether that
    is within the target. Unlike the measured BER of one block, they do not depend
    on how few bits it has.
    """

    config: AdaptiveConfig
    esn0_true_db: NDArray[np.float64]
    esn0_est_db: NDArray[np.float64]
    scheme: tuple[Modulation, ...]
    n_bits: NDArray[np.int64]
    n_errors: NDArray[np.int64]
    packets_ok: NDArray[np.int64]
    margin_db: NDArray[np.float64]
    expected_ber: NDArray[np.float64]
    target_met: NDArray[np.bool_]


@dataclass(frozen=True)
class TraceSummary:
    """Totals over one run."""

    ber: float
    n_errors: int
    n_bits: int
    goodput_bps: float
    spectral_efficiency: float
    bits_per_symbol: float
    target_met_fraction: float
    n_switches: int
