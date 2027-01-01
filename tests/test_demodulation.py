import numpy as np
import pytest

from adcs.channel import awgn
from adcs.config import Modulation
from adcs.demodulation import demodulate
from adcs.modulation import constellation, label_bits, modulate
from adcs.rng import random_bits, stream
from adcs.validation import ConfigError


@pytest.mark.parametrize("scheme", Modulation)
def test_round_trip_without_noise(scheme):
    bits = random_bits(4000, stream(2, "bits"))
    received = demodulate(modulate(bits, scheme), scheme)
    assert received.dtype == np.uint8
    np.testing.assert_array_equal(received, bits)


@pytest.mark.parametrize("scheme", Modulation)
def test_axis_decisions_equal_a_brute_force_nearest_point_search(scheme):
    z = awgn(np.zeros(20_000), 2.0, stream(3, "noise"))  # covers the whole plane
    nearest = np.argmin(np.abs(z[:, None] - constellation(scheme)), axis=1)
    expected = label_bits(scheme)[nearest].ravel()
    np.testing.assert_array_equal(demodulate(z, scheme), expected)


@pytest.mark.parametrize("z", [[], [np.nan], [[1, 2]], [np.inf + 0j]])
def test_invalid_symbols_are_rejected(z):
    with pytest.raises(ConfigError):
        demodulate(z, "QPSK")
