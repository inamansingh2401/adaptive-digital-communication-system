import numpy as np
import pytest

from adcs.modulation import modulate
from adcs.pulse_shaping import isi_db, rrc_taps, shape, shortest_span, to_passband
from adcs.rng import random_bits, stream
from adcs.validation import ConfigError


@pytest.mark.parametrize("rolloff, sps, span", [
    (0.25, 8, 16), (0.5, 8, 10), (1.0, 4, 8), (0.01, 8, 10), (0.3, 5, 6),
])  # fmt: skip
def test_taps_are_finite_symmetric_and_unit_energy(rolloff, sps, span):
    taps = rrc_taps(rolloff, sps, span)
    assert taps.size == span * sps + 1
    assert np.all(np.isfinite(taps))
    np.testing.assert_allclose(taps, taps[::-1], atol=1e-14)
    assert np.sum(taps**2) == pytest.approx(1)


@pytest.mark.parametrize("rolloff", [0.25, 0.5, 1.0])
def test_singular_points_match_their_limits(rolloff):
    # These roll-offs put a sample exactly on |t| = 1/(4*rolloff). A tiny
    # change of roll-off moves it off, and the taps must barely change.
    near = rrc_taps(rolloff - 1e-6, 8, 16)
    np.testing.assert_allclose(rrc_taps(rolloff, 8, 16), near, atol=1e-5)


def test_spectrum_matches_the_root_raised_cosine_definition():
    # Independent check in the frequency domain, where RRC is defined.
    sps, b = 8, 0.25
    taps = rrc_taps(b, sps, 200)
    f = np.array([0, 0.2, 0.375, 0.45, 0.5, 0.55, 0.625, 0.8])
    n = np.arange(taps.size) - taps.size // 2
    measured = np.abs(np.exp(-2j * np.pi * np.outer(f / sps, n)) @ taps) ** 2 / sps
    ramp = np.clip((f - (1 - b) / 2) / b, 0, 1)
    np.testing.assert_allclose(measured, np.cos(np.pi / 2 * ramp) ** 2, atol=2e-3)


def test_default_length_keeps_intersymbol_interference_below_55_db():
    taps = rrc_taps(0.25, 8, 16)
    at_symbols = np.convolve(taps, taps)[::8]
    interference = np.sum(at_symbols**2) - at_symbols.max() ** 2
    assert at_symbols.max() == pytest.approx(1)
    assert 10 * np.log10(interference) < -55


@pytest.mark.parametrize("rolloff", np.round(np.arange(0.05, 1.01, 0.05), 2))
@pytest.mark.parametrize("sps", [4, 8, 16])
def test_automatic_length_keeps_interference_low_at_every_roll_off(rolloff, sps):
    taps = rrc_taps(rolloff, sps, shortest_span(float(rolloff)))
    assert isi_db(taps, sps) < -49.5


def test_automatic_length_is_16_at_the_default_roll_off():
    assert shortest_span(0.25) == 16


def test_length_and_position_of_a_single_symbol():
    taps = rrc_taps(0.25, 8, 16)
    wave = shape([0, 1j, 0], taps, 8)
    assert wave.size == 3 * 8 + taps.size - 1
    np.testing.assert_allclose(wave[8 : 8 + taps.size], 1j * taps, atol=1e-15)
    assert np.argmax(np.abs(wave)) == 8 + 64


def test_passband_keeps_power_and_moves_the_spectrum():
    symbols = modulate(random_bits(4000, stream(1, "bits")), "QPSK")
    wave = shape(symbols, rrc_taps(0.25, 8, 16), 8)
    carrier = to_passband(wave, fc_hz=2.0, fs_hz=8.0)
    assert np.mean(carrier**2) == pytest.approx(np.mean(np.abs(wave) ** 2), rel=0.01)
    peak = np.argmax(np.abs(np.fft.rfft(carrier)) ** 2) / carrier.size * 8
    assert abs(peak - 2.0) < 0.625


@pytest.mark.parametrize("args", [
    (0, 8, 16), (1.1, 8, 16), (np.nan, 8, 16), (0.25, 1, 16), (0.25, 8.0, 16),
    (0.25, 8, 0), (0.25, 5, 5),
])  # fmt: skip
def test_invalid_filter_settings_are_rejected(args):
    with pytest.raises(ConfigError):
        rrc_taps(*args)


@pytest.mark.parametrize("symbols", [[], [np.nan], [np.inf], [[1, 2]]])
def test_invalid_symbols_are_rejected(symbols):
    with pytest.raises(ConfigError):
        shape(symbols, rrc_taps(0.25, 8, 16), 8)
