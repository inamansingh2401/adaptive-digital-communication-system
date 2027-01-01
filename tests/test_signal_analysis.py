import numpy as np
import pytest

from adcs.channel import awgn
from adcs.modulation import modulate
from adcs.pulse_shaping import rrc_taps, shape
from adcs.receiver import matched_filter
from adcs.rng import random_bits, stream
from adcs.signal_analysis import eye_traces, psd_welch, theoretical_psd
from adcs.validation import ConfigError

TAPS = rrc_taps(0.25, 8, 16)
SYMBOLS = modulate(random_bits(40_000, stream(1, "bits")), "QPSK")
WAVE = shape(SYMBOLS, TAPS, 8)


def test_eye_is_centred_on_symbol_instants():
    traces = eye_traces(matched_filter(WAVE, TAPS), 8, TAPS.size - 1, 50)
    assert traces.shape == (50, 17)
    np.testing.assert_allclose(traces[:, 8], SYMBOLS[:50], atol=0.01)


def test_eye_returns_fewer_traces_for_a_short_waveform():
    assert eye_traces(np.arange(41.0), 8, 8, 100).shape == (4, 17)
    with pytest.raises(ConfigError):
        eye_traces(np.arange(10.0), 8, 8, 5)


def test_psd_area_is_the_signal_power_and_sits_in_the_band():
    fs = 8e6
    freq, db = psd_welch(WAVE, fs)
    density = 10 ** (db / 10)
    area = density.sum() * (freq[1] - freq[0])
    assert area == pytest.approx(np.mean(np.abs(WAVE) ** 2), rel=0.02)
    in_band = np.abs(freq) <= 1.25e6 / 2
    assert density[in_band].sum() / density.sum() > 0.99


def test_psd_matches_theory_with_noise():
    fs, n0 = 8e6, 0.05
    freq, db = psd_welch(awgn(WAVE, n0, stream(1, "noise")), fs)
    error = db - theoretical_psd(TAPS, 8, freq, fs, n0)
    assert abs(error.mean()) < 0.2 and np.abs(error).max() < 2.5
