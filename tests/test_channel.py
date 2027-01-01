import numpy as np
import pytest
from scipy.special import j0
from scipy.stats import kstest

from adcs.channel import (
    awgn,
    gain_within_block,
    jakes_gains,
    rayleigh_gains,
    snr_profile,
)
from adcs.config import Profile
from adcs.rng import stream
from adcs.validation import ConfigError

N = 1_000_000


def test_noise_power_is_n0_split_equally_and_uncorrelated():
    noise = awgn(np.zeros(N), 0.2, stream(1, "noise"))
    assert np.mean(np.abs(noise) ** 2) == pytest.approx(0.2, rel=0.01)
    assert np.var(noise.real) == pytest.approx(0.1, rel=0.01)
    assert np.var(noise.imag) == pytest.approx(0.1, rel=0.01)
    assert abs(np.mean(noise.real * noise.imag)) < 5 * 0.1 / np.sqrt(N)
    assert abs(np.mean(noise[1:] * np.conj(noise[:-1]))) < 5 * 0.2 / np.sqrt(N)


def test_zero_noise_leaves_the_signal_unchanged():
    x = np.array([1, 1j, -1])
    np.testing.assert_array_equal(awgn(x, 0, stream(1, "noise")), x)


def test_rayleigh_power_and_distribution():
    h = rayleigh_gains(N, 1, stream(1, "fading"))
    assert np.mean(np.abs(h) ** 2) == pytest.approx(1, rel=0.01)
    assert kstest(np.abs(h), "rayleigh", args=(0, np.sqrt(0.5))).pvalue > 0.001
    phase = (np.angle(h) + np.pi) / (2 * np.pi)
    assert kstest(phase, "uniform").pvalue > 0.001


def test_block_fading_is_constant_within_a_block():
    h = rayleigh_gains(10, 4, stream(1, "fading"))
    assert h.size == 10
    assert [np.unique(part).size for part in (h[:4], h[4:8], h[8:])] == [1, 1, 1]
    assert np.unique(h).size == 3


def test_jakes_gains_have_unit_power_and_the_bessel_correlation():
    runs = np.array([jakes_gains(8, 0.1, stream(k, "fading")) for k in range(4000)])
    assert np.mean(np.abs(runs) ** 2) == pytest.approx(1, rel=0.05)
    start = runs[:, 0, 0]
    assert kstest(np.abs(start), "rayleigh", args=(0, np.sqrt(0.5))).pvalue > 0.001
    for blocks in (1, 3, 7):  # the model holds at every spacing, not only the first
        measured = np.mean(runs[:, blocks, 0] * np.conj(start)).real
        assert measured == pytest.approx(j0(2 * np.pi * 0.1 * blocks), abs=0.06)


def test_gain_is_continuous_between_blocks_and_constant_without_doppler():
    track = jakes_gains(5, 0.2, stream(1, "fading"))
    np.testing.assert_array_equal(track[:-1, -1], track[1:, 0])
    inside = gain_within_block(track[0], 1024)
    assert np.abs(np.diff(inside)).max() < 0.01 and np.abs(inside[-1] - inside[0]) > 0
    still = jakes_gains(5, 0, stream(1, "fading"))
    np.testing.assert_allclose(still, still[0, 0])


@pytest.mark.parametrize("kind", Profile)
def test_profiles_stay_in_range(kind):
    db = snr_profile(kind, 500, 3, 20, stream(1, "profile"))
    assert db.shape == (500,) and db.min() >= 3 - 1e-9 and db.max() <= 20 + 1e-9
    flat = snr_profile(kind, 50, 7, 7, stream(1, "profile"))
    np.testing.assert_allclose(flat, 7)


def test_same_seed_gives_same_channel():
    a, b = (awgn(np.ones(50), 1, stream(4, "noise", 2)) for _ in range(2))
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("n0", [-1, np.nan, np.inf])
def test_invalid_noise_is_rejected(n0):
    with pytest.raises(ConfigError):
        awgn([1], n0, stream(1, "noise"))
