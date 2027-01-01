import numpy as np
import pytest

from adcs import theory
from adcs.config import AdaptiveConfig, LinkConfig, Modulation, Profile, StopRule
from adcs.metrics import bit_errors, wilson_interval
from adcs.simulation import (
    compare,
    run_adaptive,
    run_fixed,
    simulate_symbols,
    simulate_waveform,
    summarise,
    sweep_ber,
)
from adcs.theory import required_esn0_db
from adcs.validation import ConfigError

Z_999 = 3.2905  # 99.9% two-sided


@pytest.mark.parametrize("path", [simulate_symbols, simulate_waveform])
@pytest.mark.parametrize("channel", ["AWGN", "Rayleigh"])
@pytest.mark.parametrize("scheme", Modulation)
def test_high_snr_gives_no_errors(path, channel, scheme):
    # One fixed fade for the burst; at 40 dB noise is negligible.
    link = LinkConfig(scheme, channel, 40, 5000, fading_block_symbols=5000, seed=3)
    result = path(link)
    assert bit_errors(result.tx_bits, result.rx_bits)[0] == 0


@pytest.mark.parametrize("scheme", Modulation)
@pytest.mark.parametrize("target", [1e-2, 1e-3])
def test_awgn_ber_and_ser_match_theory(scheme, target):
    db = required_esn0_db(scheme, "AWGN", target)
    _check_against_theory(sweep_ber(scheme, "AWGN", [db], StopRule(1000, 10**7)))


@pytest.mark.parametrize("scheme", Modulation)
def test_rayleigh_ber_and_ser_match_theory(scheme):
    _check_against_theory(
        sweep_ber(scheme, "Rayleigh", [10, 20], StopRule(1000, 10**7))
    )


def _check_against_theory(curve):
    k = curve.scheme.bits_per_symbol
    for i in range(curve.esn0_db.size):
        assert curve.n_errors[i] >= 1000
        half = (curve.ci_high[i] - curve.ci_low[i]) / 2 / 1.96 * Z_999
        assert abs(curve.ber[i] - curve.theory_ber[i]) < half
        n_symbols = curve.n_bits[i] / k
        low, high = wilson_interval(curve.ser[i] * n_symbols, n_symbols, Z_999)
        assert low < curve.theory_ser[i] < high


@pytest.mark.parametrize("sps", [4, 8])
def test_waveform_path_matches_theory(sps):
    db = required_esn0_db("16-QAM", "AWGN", 1e-2)
    errors = bits = 0
    for seed in range(5):
        r = simulate_waveform(LinkConfig("16-QAM", "AWGN", db, 20_000, seed, sps=sps))
        errors += bit_errors(r.tx_bits, r.rx_bits)[0]
        bits += r.tx_bits.size
    low, high = wilson_interval(errors, bits, Z_999)
    assert low < theory.ber("16-QAM", "AWGN", db) < high


def test_zero_errors_reports_an_upper_bound():
    curve = sweep_ber("BPSK", "AWGN", [20], StopRule(100, 100_000))
    assert curve.ber[0] == 0 and curve.ci_low[0] == 0
    assert 3e-5 < curve.ci_high[0] < 4e-5


def test_results_do_not_depend_on_the_grid_or_order():
    a = sweep_ber("QPSK", "Rayleigh", [5, 10])
    b = sweep_ber("QPSK", "Rayleigh", [10])
    assert a.ber[1] == b.ber[0]


def test_all_schemes_meet_the_same_noise_and_fades():
    noise, fades = [], []
    for scheme in Modulation:
        r = simulate_symbols(LinkConfig(scheme, "Rayleigh", 10, 500))
        fades.append(r.h)
        noise.append(r.rx_symbols - r.h * r.tx_symbols)
    np.testing.assert_array_equal(fades[0], fades[1])
    np.testing.assert_array_equal(fades[0], fades[2])
    np.testing.assert_allclose(noise[0], noise[2], atol=1e-12)


def test_compare_orders_the_schemes():
    curves = compare("AWGN", [8], StopRule(100, 200_000))
    assert curves["BPSK"].ber < curves["QPSK"].ber < curves["16-QAM"].ber


def test_waveform_length_is_limited():
    with pytest.raises(ConfigError, match="at most 20000"):
        simulate_waveform(LinkConfig(n_symbols=20_001))


def test_adaptive_run_is_causal_and_reproducible():
    config = AdaptiveConfig(profile=Profile.STEPS, n_blocks=60)
    a, b = run_adaptive(config), run_adaptive(config)
    np.testing.assert_array_equal(a.n_errors, b.n_errors)
    assert a.scheme == b.scheme and a.scheme[0] is Modulation.BPSK
    # The SNR jumps up at the second level; the scheme follows a block later.
    jump = int(np.argmax(np.diff(a.esn0_true_db) > 0)) + 1
    assert a.scheme[jump] is a.scheme[jump - 1]
    assert a.scheme[jump + 1] is not a.scheme[jump]


def test_adaptive_beats_fixed_schemes_that_meet_the_target():
    config = AdaptiveConfig(low_db=8, high_db=24, n_blocks=400)
    adaptive = summarise(run_adaptive(config))
    fixed = {s: summarise(run_fixed(config, s)) for s in Modulation}
    assert adaptive.ber <= config.target_ber
    for summary in fixed.values():
        if summary.ber <= config.target_ber:
            assert adaptive.throughput_bps > summary.throughput_bps
    assert fixed["16-QAM"].ber > config.target_ber


def test_pilots_cost_airtime_and_estimate_the_snr():
    config = AdaptiveConfig(estimator="Pilot symbols", profile="Constant",
                            low_db=12, high_db=12, n_blocks=300)  # fmt: skip
    trace = run_adaptive(config)
    error = trace.esn0_est_db - trace.esn0_true_db
    assert abs(error.mean()) < 0.3 and 0.5 < error.std() < 1.2
    assert summarise(trace).throughput_bps == pytest.approx(2e6 * 1024 / 1056, rel=0.01)
