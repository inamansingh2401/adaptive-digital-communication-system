import numpy as np
import pytest
from scipy.integrate import quad

from adcs.config import ChannelType, Modulation
from adcs.modulation import constellation, label_bits
from adcs.theory import ber, required_esn0_db, ser
from adcs.validation import ConfigError


def _axis_probabilities(scheme, n0):
    """P(decide level j | sent level i) on one axis, from first principles."""
    levels = np.unique(np.round(constellation(scheme).real, 12))
    edges = np.r_[-np.inf, (levels[1:] + levels[:-1]) / 2, np.inf]
    from scipy.stats import norm

    cdf = norm.cdf((edges[None, :] - levels[:, None]) / np.sqrt(n0 / 2))
    return levels, np.diff(cdf, axis=1)


@pytest.mark.parametrize("scheme", Modulation)
@pytest.mark.parametrize("db", [-3, 5, 12])
def test_awgn_matches_integration_over_decision_regions(scheme, db):
    levels, p = _axis_probabilities(scheme, 10 ** (-db / 10))
    points, bits = constellation(scheme), label_bits(scheme)
    i = np.argmin(np.abs(points.real[:, None] - levels), axis=1)
    prob = p[np.ix_(i, i)]
    if scheme is not Modulation.BPSK:
        q = np.argmin(np.abs(points.imag[:, None] - levels), axis=1)
        prob = prob * p[np.ix_(q, q)]
    wrong_bits = (bits[:, None] != bits[None, :]).mean(axis=2)
    assert ber(scheme, "AWGN", db) == pytest.approx((prob * wrong_bits).sum() / len(i))
    assert ser(scheme, "AWGN", db) == pytest.approx(1 - np.trace(prob) / len(i))


@pytest.mark.parametrize("rate", [ber, ser])
@pytest.mark.parametrize("scheme", Modulation)
@pytest.mark.parametrize("db", [0, 10, 25])
def test_rayleigh_equals_awgn_averaged_over_exponential_snr(rate, scheme, db):
    mean = 10 ** (db / 10)

    def integrand(u):  # u = |h|^2
        return rate(scheme, "AWGN", 10 * np.log10(mean * u)) * np.exp(-u)

    points = np.array([1e-12, 0.1 / mean, 1 / mean, 10 / mean, 100 / mean, 50])
    edges = np.unique(np.clip(points, 1e-12, 50))
    expected = sum(
        quad(integrand, a, b, epsabs=1e-13)[0]
        for a, b in zip(edges[:-1], edges[1:], strict=True)
    )
    assert rate(scheme, "Rayleigh", db) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("channel", ChannelType)
@pytest.mark.parametrize("scheme", Modulation)
def test_rates_fall_with_snr_and_bound_each_other(channel, scheme):
    db = np.linspace(-10, 40, 101)
    b, s = ber(scheme, channel, db), ser(scheme, channel, db)
    assert np.all(np.diff(b) <= 0)
    assert np.all(b <= s * (1 + 1e-9))
    assert np.all(s <= scheme.bits_per_symbol * b * (1 + 1e-9))


def test_known_values():
    # BPSK needs Eb/N0 = 9.6 dB for 1e-5, the standard textbook figure.
    assert required_esn0_db("BPSK", "AWGN", 1e-5) == pytest.approx(9.59, abs=0.01)
    awgn = [required_esn0_db(s, "AWGN", 1e-3) for s in Modulation]
    np.testing.assert_allclose(awgn, [6.79, 9.80, 16.54], atol=0.01)
    fading = [required_esn0_db(s, "Rayleigh", 1e-3) for s in Modulation]
    np.testing.assert_allclose(fading, [23.97, 26.98, 32.97], atol=0.01)


@pytest.mark.parametrize("channel", ChannelType)
@pytest.mark.parametrize("scheme", Modulation)
@pytest.mark.parametrize("target", [1e-1, 1e-3, 1e-5])
def test_required_snr_inverts_the_ber(scheme, channel, target):
    db = required_esn0_db(scheme, channel, target)
    assert ber(scheme, channel, db) == pytest.approx(target, rel=1e-3)


def test_invalid_inputs_are_rejected():
    with pytest.raises(ConfigError):
        ber("QPSK", "AWGN", np.nan)
    with pytest.raises(ConfigError):
        required_esn0_db("QPSK", "AWGN", 0.5)
