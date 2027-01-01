import numpy as np
import pytest

from adcs.channel import awgn
from adcs.modulation import modulate
from adcs.pulse_shaping import rrc_taps, shape
from adcs.receiver import equalise, estimate_channel, matched_filter_and_sample
from adcs.rng import random_bits, stream
from adcs.validation import ConfigError

TAPS = rrc_taps(0.25, 8, 16)


def _symbols(n, scheme="QPSK", seed=1):
    k = {"BPSK": 1, "QPSK": 2, "16-QAM": 4}[scheme]
    return modulate(random_bits(n * k, stream(seed, "bits")), scheme)


def test_matched_filter_recovers_every_symbol():
    symbols = _symbols(3000, "16-QAM")
    y = matched_filter_and_sample(shape(symbols, TAPS, 8), TAPS, 8, 3000)
    assert y.size == 3000
    assert 10 * np.log10(np.mean(np.abs(y - symbols) ** 2)) < -55


def test_noise_after_the_matched_filter_is_n0_and_white():
    # This is why no samples-per-symbol factor appears in the noise variance.
    n = 100_000
    noise = awgn(np.zeros(n * 8 + TAPS.size - 1), 0.1, stream(1, "noise"))
    y = matched_filter_and_sample(noise, TAPS, 8, n)
    assert np.mean(np.abs(y) ** 2) == pytest.approx(0.1, rel=0.02)
    assert abs(np.mean(y[1:] * np.conj(y[:-1]))) < 5 * 0.1 / np.sqrt(n)


def test_equaliser_removes_gain_and_phase():
    symbols = _symbols(100)
    h = 0.3 * np.exp(2j)
    np.testing.assert_allclose(equalise(h * symbols, h), symbols, atol=1e-12)
    per_symbol = np.linspace(0.1, 2, 100) * np.exp(1j * np.arange(100))
    np.testing.assert_allclose(equalise(per_symbol * symbols, per_symbol), symbols)


def test_equaliser_survives_a_zero_gain():
    assert np.all(np.isfinite(equalise([1 + 1j], [0])))


def test_channel_estimate_is_unbiased_with_the_expected_spread():
    h, n0, n_pilots = 0.8 * np.exp(1j), 0.1, 32
    pilots = _symbols(n_pilots)
    rng = stream(5, "pilot_noise")
    runs = [estimate_channel(awgn(h * pilots, n0, rng), pilots) for _ in range(5000)]
    h_hat = np.array([r[0] for r in runs])
    assert abs(h_hat.mean() - h) < 5 * np.sqrt(n0 / n_pilots / 5000)
    assert np.var(h_hat) == pytest.approx(n0 / n_pilots, rel=0.1)
    assert np.mean([r[1] for r in runs]) == pytest.approx(n0, rel=0.02)


def test_invalid_inputs_are_rejected():
    with pytest.raises(ConfigError, match="too short"):
        matched_filter_and_sample(np.ones(50), TAPS, 8, 10)
    with pytest.raises(ConfigError, match="equal length"):
        equalise([1, 2, 3], [1, 2])
    with pytest.raises(ConfigError):
        estimate_channel([1], [1])
