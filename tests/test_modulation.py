import numpy as np
import pytest

from adcs.config import Modulation
from adcs.modulation import constellation, label_bits, modulate
from adcs.rng import random_bits, stream
from adcs.validation import ConfigError

# Written out by hand from the TS 38.211 layout, not computed, so that a
# mistake in the formula cannot hide in the test.
QAM16 = {
    "0000": 1 + 1j, "0001": 1 + 3j, "0010": 3 + 1j, "0011": 3 + 3j,
    "0100": 1 - 1j, "0101": 1 - 3j, "0110": 3 - 1j, "0111": 3 - 3j,
    "1000": -1 + 1j, "1001": -1 + 3j, "1010": -3 + 1j, "1011": -3 + 3j,
    "1100": -1 - 1j, "1101": -1 - 3j, "1110": -3 - 1j, "1111": -3 - 3j,
}  # fmt: skip
QPSK = {"00": 1 + 1j, "01": 1 - 1j, "10": -1 + 1j, "11": -1 - 1j}
TABLES = {
    "BPSK": ({"0": 1, "1": -1}, 1),
    "QPSK": (QPSK, 2),
    "16-QAM": (QAM16, 10),
}


@pytest.mark.parametrize("scheme", Modulation)
def test_every_bit_group_maps_to_the_reference_point(scheme):
    table, energy = TABLES[scheme]
    assert len(table) == 2**scheme.bits_per_symbol
    for label, point in table.items():
        symbol = modulate([int(b) for b in label], scheme)
        np.testing.assert_allclose(symbol, [point / np.sqrt(energy)], atol=1e-15)


@pytest.mark.parametrize("scheme", Modulation)
def test_unit_average_energy_and_zero_mean(scheme):
    points = constellation(scheme)
    assert np.mean(np.abs(points) ** 2) == pytest.approx(1, abs=1e-12)
    assert np.mean(points) == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("scheme, expected", [
    ("BPSK", 2), ("QPSK", np.sqrt(2)), ("16-QAM", 2 / np.sqrt(10)),
])  # fmt: skip
def test_minimum_distance_and_gray_neighbours(scheme, expected):
    points, bits = constellation(scheme), label_bits(scheme)
    distance = np.abs(points[:, None] - points[None, :])
    np.fill_diagonal(distance, np.inf)
    assert distance.min() == pytest.approx(expected)
    bit_changes = (bits[:, None] != bits[None, :]).sum(axis=2)
    assert np.all(bit_changes[np.isclose(distance, distance.min())] == 1)


@pytest.mark.parametrize("scheme", Modulation)
def test_symbol_order_is_preserved(scheme):
    bits = random_bits(400, stream(3, "bits"))
    symbols = modulate(bits, scheme)
    assert symbols.dtype == np.complex128
    nearest = np.argmin(np.abs(symbols[:, None] - constellation(scheme)), axis=1)
    np.testing.assert_array_equal(label_bits(scheme)[nearest].ravel(), bits)


def test_points_are_read_only():
    with pytest.raises(ValueError):
        constellation("QPSK")[0] = 0


@pytest.mark.parametrize("bits", [
    [], [0, 1, 1], [0, 2], [0, -1], [0, 256], [0.5, 1], [np.nan, 1], [[0, 1]],
    ["0", "1"],
])  # fmt: skip
def test_invalid_bits_are_rejected(bits):
    with pytest.raises(ConfigError):
        modulate(bits, "QPSK")


@pytest.mark.parametrize("scheme", ["64-QAM", "qpsk", "", None])
def test_unknown_scheme_is_rejected(scheme):
    with pytest.raises(ConfigError, match="scheme must be one of"):
        modulate([0, 1], scheme)
