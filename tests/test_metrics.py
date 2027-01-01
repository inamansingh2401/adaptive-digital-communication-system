import numpy as np
import pytest

from adcs import metrics
from adcs.validation import ConfigError

TX = [0, 0, 0, 0, 1, 1, 1, 1]
RX = [0, 1, 0, 0, 0, 0, 1, 1]


def test_error_counts():
    assert metrics.bit_errors(TX, RX) == (3, 3 / 8)
    assert metrics.symbol_errors(TX, RX, 2) == (2, 2 / 4)
    assert metrics.errors_per_group(TX, RX, 4).tolist() == [1, 2]


def test_wilson_interval():
    low, high = metrics.wilson_interval(10, 100)
    assert (low, high) == pytest.approx((0.0552, 0.1744), abs=1e-4)
    low, high = metrics.wilson_interval(0, 10_000)
    assert low == 0 and 3e-4 < high < 4e-4
    assert metrics.wilson_interval(5, 5)[1] == 1


def test_wilson_interval_covers_the_truth_about_95_percent_of_the_time():
    draws = np.random.default_rng(1).binomial(2000, 0.01, 4000)
    bounds = np.array([metrics.wilson_interval(e, 2000) for e in draws])
    covered = np.mean((bounds[:, 0] <= 0.01) & (0.01 <= bounds[:, 1]))
    assert 0.93 < covered < 0.97


def test_rates_and_conversions():
    assert metrics.goodput_bps(3, 128, 1) == 384
    assert metrics.spectral_efficiency(4e6, 1e6, 0.25) == pytest.approx(3.2)
    assert metrics.esn0_to_ebn0_db(10, 4) == pytest.approx(3.979, abs=1e-3)
    assert metrics.db_to_linear(20) == pytest.approx(100)


def test_packets_ok_ignores_leftover_bits():
    assert metrics.packets_ok(TX, RX, 2) == (2, 4)
    assert metrics.packets_ok(TX, RX, 3) == (0, 2)
    with pytest.raises(ConfigError):
        metrics.packets_ok(TX, RX, 9)


def test_evm_is_relative_to_the_reference():
    ref = np.array([2, -2j])
    assert metrics.evm_rms(1.1 * ref, ref) == pytest.approx(0.1)


def test_invalid_inputs_are_rejected():
    for call in (
        lambda: metrics.bit_errors([0, 1], [0]),
        lambda: metrics.symbol_errors([0, 1, 1], [0, 1, 1], 2),
        lambda: metrics.wilson_interval(5, 0),
        lambda: metrics.wilson_interval(5, 4),
        lambda: metrics.goodput_bps(5, 128, 0),
    ):
        with pytest.raises(ConfigError):
            call()
