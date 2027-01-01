"""Complete experiments. This is the only module that connects the others.

Two paths give the same error rates:

* waveform path: bits, symbols, pulse, channel, matched filter, decisions;
* symbol path: the same without pulses, y = h*s + n, for long BER runs.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from adcs import metrics, theory
from adcs.adaptive import AdaptiveController
from adcs.channel import (
    awgn,
    gain_within_block,
    jakes_gains,
    rayleigh_gains,
    snr_profile,
)
from adcs.config import (
    PACKET_BITS,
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

# Trust the SNR measured on decided data up to this far above the pilot estimate.
# Wrong decisions land near the wrong point, so they hide noise and read too high.
DECISION_GATE_DB = 3.0

Progress = Callable[[float], None]


def _source(seed: int, scheme: Modulation, n_symbols: int, *key: int):
    """Draw bits and map them. Each scheme has its own data stream."""
    rng = stream(seed, "bits", list(Modulation).index(scheme), *key)
    bits = random_bits(n_symbols * scheme.bits_per_symbol, rng)
    return bits, modulate(bits, scheme)


def simulate_symbols(link: LinkConfig, *key: int) -> LinkResult:
    """Run the symbol path: y = h*s + n at one sample per symbol.

    Noise and fading streams do not depend on the scheme, so all schemes meet
    exactly the same channel. They do not depend on the SNR either, so raising
    the SNR keeps the same fade and only shrinks the noise. ``key`` selects
    independent repetitions.
    """
    n0 = float(1 / metrics.db_to_linear(link.esn0_db))
    bits, symbols = _source(link.seed, link.scheme, link.n_symbols, *key)
    if link.channel is ChannelType.RAYLEIGH:
        rng = stream(link.seed, "fading", *key)
        h = rayleigh_gains(link.n_symbols, link.fading_block_symbols, rng)
    else:
        h = np.ones(link.n_symbols, dtype=complex)
    y = awgn(h * symbols, n0, stream(link.seed, "noise", *key))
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


def burst_esn0_db(link: LinkConfig) -> float:
    """Return the Es/N0 of the waveform path's burst, its one fade included."""
    return link.esn0_db + 20 * float(np.log10(abs(_burst_gain(link)[0])))


def _burst_gain(link: LinkConfig) -> np.ndarray:
    if link.channel is ChannelType.RAYLEIGH:
        return rayleigh_gains(1, 1, stream(link.seed, "fading"))
    return np.ones(1, dtype=complex)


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
    n0 = float(1 / metrics.db_to_linear(link.esn0_db))
    bits, symbols = _source(link.seed, link.scheme, link.n_symbols)
    taps = rrc_taps(link.rolloff, link.sps, link.filter_span)
    tx = shape(symbols, taps, link.sps).astype(complex)
    h = _burst_gain(link)
    rx = awgn(h * tx, n0, stream(link.seed, "noise"))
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
        chunk = ok = packets = 0
        while True:
            left = -(-(stop.max_bits - int(histogram.sum()) * k) // k)
            size = max(PACKET_BITS, min(stop.chunk_symbols, left))
            link = LinkConfig(scheme, channel, db, size, seed)
            result = simulate_symbols(link, snr_key(db), chunk)
            per_symbol = metrics.errors_per_group(result.tx_bits, result.rx_bits, k)
            histogram += np.bincount(per_symbol, minlength=k + 1)
            sent = metrics.packets_ok(result.tx_bits, result.rx_bits, PACKET_BITS)
            ok, packets = ok + sent[0], packets + sent[1]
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
        ser = 1 - histogram[0] / n_symbols
        rows.append((p, ser, low, high, n_bits, errors, ok / packets))
        if progress:
            progress((index + 1) / grid.size)
    measured, ser, low, high, n_bits, errors, success = (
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
        packet_success=success,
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
        tracks = jakes_gains(n_blocks, config.doppler_norm, stream(seed, "fading"))
    else:
        tracks = np.ones((n_blocks, 2), dtype=complex)

    true_db, estimates, schemes, margins, expected, rows = [], [], [], [], [], []
    for n, (track, n0) in enumerate(
        zip(tracks, 1 / metrics.db_to_linear(mean_db), strict=True)
    ):
        schemes.append(scheme)
        margins.append(margin())
        h = gain_within_block(track, config.block_symbols)
        snr_db = 10 * np.log10(np.maximum(np.abs(h) ** 2, 1e-12) / n0)
        true_db.append(10 * np.log10(np.mean(10 ** (snr_db / 10))))
        expected.append(np.mean(theory.ber(scheme, ChannelType.AWGN, snr_db)))

        bits, symbols = _source(seed, scheme, config.block_symbols, 0, n)
        y = awgn(h * symbols, n0, stream(seed, "noise", 0, n))
        if config.estimator is Estimator.PILOT:
            h_used, pilot_db = _estimate_from_pilots(config, track, n0, n)
            received = demodulate(equalise(y, h_used), scheme)
            estimate = _refine_snr(pilot_db, y, modulate(received, scheme))
        else:
            received = demodulate(equalise(y, h), scheme)
            estimate = true_db[-1]
        errors, _ = metrics.bit_errors(bits, received)
        intact, _ = metrics.packets_ok(bits, received, config.packet_bits)
        rows.append((bits.size, errors, intact))
        estimates.append(estimate)
        scheme = feedback(estimate, errors, bits.size)
        if progress:
            progress((n + 1) / n_blocks)

    n_bits, n_errors, packets_ok = np.array(rows).T
    expected = np.array(expected)
    return AdaptiveTrace(
        config=config,
        esn0_true_db=np.array(true_db),
        esn0_est_db=np.array(estimates),
        scheme=tuple(schemes),
        n_bits=n_bits,
        n_errors=n_errors,
        packets_ok=packets_ok,
        margin_db=np.array(margins),
        expected_ber=expected,
        target_met=expected <= config.target_ber * (1 + 1e-9),
    )


def _estimate_from_pilots(config: AdaptiveConfig, track, n0: float, block: int):
    """Return (gain, Es/N0 in dB) from known QPSK symbols spread over the block.

    One gain serves the whole block, so movement within it causes errors.
    """
    count = config.n_pilots
    pilots = modulate(
        random_bits(2 * count, stream(config.seed, "pilot_bits", block)),
        Modulation.QPSK,
    )
    h = gain_within_block(track, count)
    received = awgn(h * pilots, n0, stream(config.seed, "pilot_noise", block))
    h_hat, n0_hat = estimate_channel(received, pilots)
    # Undo two biases: the mean of 1/n0_hat is (P-1)/(P-2)/n0, and |h_hat|^2 is
    # too large by n0/P.
    snr = abs(h_hat) ** 2 / n0_hat * (count - 2) / (count - 1) - 1 / count
    return h_hat, 10 * np.log10(max(snr, 1e-3))


def _refine_snr(pilot_db: float, y, decided) -> float:
    """Measure Es/N0 again, with the decided data symbols as extra pilots.

    A block has far more data than pilots, so this is several times less noisy.
    It is only valid while most decisions are right; see DECISION_GATE_DB.
    """
    h_hat, n0_hat = estimate_channel(y, decided)
    data_db = 10 * np.log10(max(abs(h_hat) ** 2 / n0_hat, 1e-3))
    return pilot_db if data_db > pilot_db + DECISION_GATE_DB else float(data_db)


def summarise(trace: AdaptiveTrace) -> TraceSummary:
    """Total a run. Airtime includes pilots when they are used."""
    config = trace.config
    pilots = config.n_pilots if config.estimator is Estimator.PILOT else 0
    n_symbols = config.n_blocks * (config.block_symbols + pilots)
    airtime = n_symbols / config.symbol_rate_hz
    bits, errors = int(trace.n_bits.sum()), int(trace.n_errors.sum())
    goodput = metrics.goodput_bps(
        int(trace.packets_ok.sum()), config.packet_bits, airtime
    )
    return TraceSummary(
        ber=errors / bits,
        n_errors=errors,
        n_bits=bits,
        goodput_bps=goodput,
        spectral_efficiency=metrics.spectral_efficiency(
            goodput, config.symbol_rate_hz, config.rolloff
        ),
        bits_per_symbol=bits / (config.n_blocks * config.block_symbols),
        target_met_fraction=float(trace.target_met.mean()),
        n_switches=sum(
            a != b for a, b in zip(trace.scheme, trace.scheme[1:], strict=False)
        ),
    )
