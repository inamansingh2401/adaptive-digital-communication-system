import numpy as np
import pytest

from adcs.rng import random_bits, snr_key, stream
from adcs.validation import ConfigError


def test_streams_are_reproducible_and_distinct():
    def draw(*args):
        return tuple(stream(*args).integers(0, 2**60, 4))

    assert draw(7, "bits", 1, 2) == draw(7, "bits", 1, 2)
    others = [(8, "bits", 1, 2), (7, "noise", 1, 2), (7, "bits", 2, 1), (7, "bits")]
    assert len({draw(7, "bits", 1, 2), *(draw(*o) for o in others)}) == 5


def test_snr_key_is_non_negative_and_distinct():
    grid = np.arange(-10, 40, 0.25)
    keys = [snr_key(db) for db in grid]
    assert min(keys) >= 0 and len(set(keys)) == grid.size


def test_bits_are_binary_and_balanced():
    n = 100_000
    bits = random_bits(n, stream(1, "bits"))
    assert bits.dtype == np.uint8 and set(np.unique(bits)) == {0, 1}
    # Standard deviation of the mean is 0.5/sqrt(n); allow five of them.
    assert abs(bits.mean() - 0.5) < 5 * 0.5 / np.sqrt(n)


def test_invalid_requests_are_rejected():
    with pytest.raises(ConfigError):
        random_bits(0, stream(1, "bits"))
    with pytest.raises(ConfigError):
        stream(1, "coffee")
