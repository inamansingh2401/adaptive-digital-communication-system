"""Complete experiments. This is the only module that connects the others.

Two paths give the same error rates:

* waveform path: bits, symbols, pulse, channel, matched filter, decisions;
* symbol path: the same without pulses, y = h*s + n, for long BER runs.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from scipy.special import j0

from adcs import metrics, theory
from adcs.adaptive import AdaptiveController
from adcs.channel import (
    awgn,
    correlated_block_gains,
    rayleigh_gains,
    snr_profile,
)
from adcs.config import (
    AdaptiveConfig,
    ChannelType,
    Estimator,
    LinkConfig,
    Modulation,
    StopRule,
    as_enum,
    check_esn0_db,
    check_seed,
)
from adcs.demodulation import demodulate
from adcs.modulation import modulate
from adcs.pulse_shaping import rrc_taps, shape
from adcs.receiver import (
    equalise,
    estimate_channel,
    matched_filter,
    matched_filter_and_sample,
)
from adcs.results import AdaptiveTrace, BerCurve, LinkResult, TraceSummary
from adcs.rng import random_bits, snr_key, stream
from adcs.validation import ConfigError

MAX_WAVEFORM_SYMBOLS = 20_000

Progress = Callable[[float], None]


def _source(seed: int, scheme: Modulation, n_symbols: int, key: int, chunk: int):
    """Draw bits and map them. Each scheme has its own data stream."""
    rng = stream(seed, "bits", list(Modulation).index(scheme), key, chunk)
    bits = random_bits(n_symbols * scheme.bits_per_symbol, rng)
    return bits, modulate(bits, scheme)


def simulate_symbols(link: LinkConfig, chunk: int = 0) -> LinkResult:
    """Run the symbol path: y = h*s + n at one sample per symbol.

    Noise and fading streams do not depend on the scheme, so all schemes meet
    exactly the same channel. ``chunk`` selects independent repetitions.
    """
    key = snr_key(link.esn0_db)
    n0 = float(1 / metrics.db_to_linear(link.esn0_db))
    bits, symbols = _source(link.seed, link.scheme, link.n_symbols, key, chunk)
    if link.channel is ChannelType.RAYLEIGH:
        rng = stream(link.seed, "fading", key, chunk)
        h = rayleigh_gains(link.n_symbols, link.fading_block_symbols, rng)
    else:
        h = np.ones(link.n_symbols, dtype=complex)
    y = awgn(h * symbols, n0, stream(link.seed, "noise", key, chunk))
    z = equalise(y, h)
    return LinkResult(
        config=link,
        tx_bits=bits,
        rx_bits=demodulate(z, link.scheme),
        tx_symbols=symbols,
        rx_symbols=y,
        eq_symbols=z,
        h=h,
        n0=n0,
    )


def simulate_waveform(link: LinkConfig) -> LinkResult:
    """Run the full chain with pulse shaping and a matched filter.

    In Rayleigh fading the whole burst shares one gain, because a gain that
    jumps inside a pulse would break the matched filter.
    """
    if link.n_symbols > MAX_WAVEFORM_SYMBOLS:
        raise ConfigError(
            f"the waveform path handles at most {MAX_WAVEFORM_SYMBOLS} symbols, "
            f"got {link.n_symbols}"
        )
    key = snr_key(link.esn0_db)
    n0 = float(1 / metrics.db_to_linear(link.esn0_db))
    bits, symbols = _source(link.seed, link.scheme, link.n_symbols, key, 0)
    taps = rrc_taps(link.rolloff, link.sps, link.span)
    tx = shape(symbols, taps, link.sps).astype(complex)
    h = np.ones(1, dtype=complex)
    if link.channel is ChannelType.RAYLEIGH:
        h = rayleigh_gains(1, 1, stream(link.seed, "fading", key, 0))
    rx = awgn(h * tx, n0, stream(link.seed, "noise", key, 0))
    y = matched_filter_and_sample(rx, taps, link.sps, link.n_symbols)
    z = equalise(y, h)
    return LinkResult(
        config=link,
        tx_bits=bits,
        rx_bits=demodulate(z, link.scheme),
        tx_symbols=symbols,
        rx_symbols=y,
        eq_symbols=z,
        h=h,
        n0=n0,
        taps=taps,
        tx_waveform=tx,
        rx_waveform=rx,
        mf_waveform=equalise(matched_filter(rx, taps), h),
    )


def sweep_ber(
    scheme: Modulation | str,
    channel: ChannelType | str,
    esn0_db: Sequence[float],
    stop: StopRule | None = None,
    seed: int = LinkConfig.seed,
    progress: Progress | None = None,
) -> BerCurve:
    """Measure BER and SER at each SNR and attach the theoretical values.

    Rayleigh points draw a new gain for every symbol. Bits of one symbol share
    its gain and noise, so their errors are not independent. The confidence
    interval allows for that by shrinking the sample size by the measured
    variance inflation (the design effect).
    """
    scheme = as_enum(Modulation, scheme, "scheme")
    channel = as_enum(ChannelType, channel, "channel")
    stop = stop or StopRule()
    seed = check_seed(seed)
    grid = np.array([check_esn0_db(db) for db in np.atleast_1d(esn0_db)])
    k = scheme.bits_per_symbol
    rows = []
    for index, db in enumerate(grid):
        histogram = np.zeros(k + 1, dtype=np.int64)  # symbols with 0..k bad bits
        weights = np.arange(k + 1)
        chunk = 0
        while True:
            left = -(-(stop.max_bits - int(histogram.sum()) * k) // k)
            size = max(100, min(stop.chunk_symbols, left))
            link = LinkConfig(scheme, channel, db, size, seed)
            result = simulate_symbols(link, chunk)
            per_symbol = metrics.errors_per_group(result.tx_bits, result.rx_bits, k)
            histogram += np.bincount(per_symbol, minlength=k + 1)
            chunk += 1
            n_symbols = int(histogram.sum())
            errors = int(histogram @ weights)
            if errors >= stop.min_errors or n_symbols * k >= stop.max_bits:
                break
        n_bits = n_symbols * k
        p = errors / n_bits
        inflation = 1.0
        if 0 < p < 1:
            variance = (histogram @ weights**2) / n_symbols - (k * p) ** 2
            inflation = max(1.0, variance / (k * p * (1 - p)))
        low, high = metrics.wilson_interval(errors / inflation, n_bits / inflation)
        rows.append((p, 1 - histogram[0] / n_symbols, low, high, n_bits, errors))
        if progress:
            progress((index + 1) / grid.size)
    measured, ser, low, high, n_bits, errors = (
        np.array(c) for c in zip(*rows, strict=True)
    )
    return BerCurve(
        scheme=scheme,
        channel=channel,
        esn0_db=grid,
        ber=measured,
        ser=ser,
        ci_low=low,
        ci_high=high,
        n_bits=n_bits,
        n_errors=errors,
        theory_ber=theory.ber(scheme, channel, grid),
        theory_ser=theory.ser(scheme, channel, grid),
    )


def compare(
    channel: ChannelType | str,
    esn0_db: Sequence[float],
    stop: StopRule | None = None,
    seed: int = LinkConfig.seed,
    progress: Progress | None = None,
) -> dict[Modulation, BerCurve]:
    """Sweep all schemes over the same channel realisations."""
    curves = {}
    for i, scheme in enumerate(Modulation):

        def step(done: float, i: int = i) -> None:
            if progress:
                progress((i + done) / len(Modulation))

        curves[scheme] = sweep_ber(scheme, channel, esn0_db, stop, seed, step)
    return curves


def run_adaptive(
    config: AdaptiveConfig, progress: Progress | None = None
) -> AdaptiveTrace:
    """Run the controller. Block n uses feedback from block n-1 only."""
    controller = AdaptiveController(config)

    def feedback(esn0_est_db: float, errors: int, bits: int) -> Modulation:
        controller.report_ber(errors, bits)
        return controller.select(esn0_est_db)

    return _run_blocks(
        config, Modulation.BPSK, feedback, lambda: controller.margin_db, progress
    )


def run_fixed(config: AdaptiveConfig, scheme: Modulation | str) -> AdaptiveTrace:
    """Run one scheme over the same channel history, as a baseline."""
    scheme = as_enum(Modulation, scheme, "scheme")
    return _run_blocks(config, scheme, lambda *_: scheme, lambda: 0.0, None)


def _run_blocks(config, scheme, feedback, margin, progress) -> AdaptiveTrace:
    seed, n_blocks = config.seed, config.n_blocks
    mean_db = snr_profile(
        config.profile, n_blocks, config.low_db, config.high_db, stream(seed, "profile")
    )
    if config.channel is ChannelType.RAYLEIGH:
        # Clarke/Jakes correlation between neighbouring blocks.
        rho = max(0.0, float(j0(2 * np.pi * config.doppler_norm)))
        gains = correlated_block_gains(n_blocks, rho, stream(seed, "fading"))
    else:
        gains = np.ones(n_blocks, dtype=complex)
    noise_power = 1 / metrics.db_to_linear(mean_db)
    true_db = 10 * np.log10(np.maximum(np.abs(gains) ** 2, 1e-12) / noise_power)

    estimates, schemes, margins, rows = [], [], [], []
    for n, (h, n0) in enumerate(zip(gains, noise_power, strict=True)):
        schemes.append(scheme)
        margins.append(margin())
        bits, symbols = _source(seed, scheme, config.block_symbols, 0, n)
        y = awgn(h * symbols, n0, stream(seed, "noise", 0, n))
        if config.estimator is Estimator.PILOT:
            h_used, estimate = _estimate_from_pilots(config, h, n0, n)
        else:
            h_used, estimate = h, true_db[n]
        received = demodulate(equalise(y, h_used), scheme)
        errors, _ = metrics.bit_errors(bits, received)
        per_packet = metrics.errors_per_group(bits, received, config.packet_bits)
        rows.append((bits.size, errors, int(np.sum(per_packet == 0))))
        estimates.append(estimate)
        scheme = feedback(estimate, errors, bits.size)
        if progress:
            progress((n + 1) / n_blocks)

    n_bits, n_errors, packets_ok = np.array(rows).T
    expected = np.array(
        [
            theory.ber(s, ChannelType.AWGN, db)
            for s, db in zip(schemes, true_db, strict=True)
        ]
    )
    return AdaptiveTrace(
        config=config,
        esn0_true_db=true_db,
        esn0_est_db=np.array(estimates),
        scheme=tuple(schemes),
        n_bits=n_bits,
        n_errors=n_errors,
        packets_ok=packets_ok,
        margin_db=np.array(margins),
        expected_ber=expected,
        target_met=expected <= config.target_ber * (1 + 1e-9),
    )


def _estimate_from_pilots(config: AdaptiveConfig, h: complex, n0: float, block: int):
    """Return (gain estimate, Es/N0 estimate in dB) from known QPSK symbols."""
    pilots = modulate(
        random_bits(2 * config.n_pilots, stream(config.seed, "pilot_bits", block)),
        Modulation.QPSK,
    )
    received = awgn(h * pilots, n0, stream(config.seed, "pilot_noise", block))
    h_hat, n0_hat = estimate_channel(received, pilots)
    # |h_hat|^2 is too large by n0/n_pilots on average.
    snr = abs(h_hat) ** 2 / n0_hat - 1 / config.n_pilots
    return h_hat, 10 * np.log10(max(snr, 1e-3))


def summarise(trace: AdaptiveTrace) -> TraceSummary:
    """Total a run. Airtime includes pilots when they are used."""
    config = trace.config
    pilots = config.n_pilots if config.estimator is Estimator.PILOT else 0
    n_symbols = config.n_blocks * (config.block_symbols + pilots)
    airtime = n_symbols / config.symbol_rate_hz
    bits, errors = int(trace.n_bits.sum()), int(trace.n_errors.sum())
    throughput = metrics.throughput_bps(bits - errors, airtime)
    return TraceSummary(
        ber=errors / bits,
        throughput_bps=throughput,
        goodput_bps=metrics.goodput_bps(
            int(trace.packets_ok.sum()), config.packet_bits, airtime
        ),
        spectral_efficiency=metrics.spectral_efficiency(
            throughput, config.symbol_rate_hz, config.rolloff
        ),
        bits_per_symbol=bits / (config.n_blocks * config.block_symbols),
        target_met_fraction=float(trace.target_met.mean()),
        n_switches=sum(
            a != b for a, b in zip(trace.scheme, trace.scheme[1:], strict=False)
        ),
    )
