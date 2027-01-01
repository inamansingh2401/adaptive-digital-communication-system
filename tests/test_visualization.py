"""Charts must draw the right data, not merely draw."""

import numpy as np
import pytest

from adcs import visualization as viz
from adcs.config import AdaptiveConfig, LinkConfig, Modulation, StopRule
from adcs.simulation import compare, run_adaptive, simulate_waveform

LINK = simulate_waveform(LinkConfig("16-QAM", "AWGN", 20, 4000))
GRID = [0.0, 5.0, 10.0, 25.0]
CURVES = list(compare("AWGN", GRID, StopRule(100, 200_000)).values())


def _trace(figure, name):
    return next(t for t in figure.data if t.name == name)


def test_ber_chart_draws_theory_and_simulation_at_the_right_snr():
    for axis, shift in (("Es/N0", 0), ("Eb/N0", -10 * np.log10(4))):
        figure = viz.ber_fig(CURVES, axis=axis)
        curve = CURVES[2]
        line = _trace(figure, "16-QAM theory")
        at = np.interp(np.array(GRID) + shift, line.x, np.log(line.y))
        np.testing.assert_allclose(np.exp(at), curve.theory_ber, rtol=0.02)
        dots = _trace(figure, "16-QAM simulated")
        seen = curve.n_errors > 0
        np.testing.assert_allclose(dots.x, np.array(GRID)[seen] + shift)
        np.testing.assert_array_equal(dots.y, curve.ber[seen])
        bound = _trace(figure, "BPSK no errors, upper bound")
        assert bound.x[-1] == pytest.approx(25 + shift * (axis == "Es/N0"))
        assert bound.y[-1] == CURVES[0].ci_high[-1] > 0


def test_eye_is_widest_open_at_the_marked_instant():
    figure = viz.eye_fig(LINK, 200)
    for trace, part in zip(figure.data, (np.real, np.imag), strict=True):
        at_zero = np.asarray(trace.y)[np.asarray(trace.x) == 0]
        np.testing.assert_allclose(at_zero, part(LINK.eq_symbols[:200]), atol=1e-12)


@pytest.mark.parametrize("kind", ["tx", "mf"])
def test_waveform_dots_sit_on_the_symbols(kind):
    dots = viz.waveform_fig(LINK, kind).data[1]
    expected = LINK.eq_symbols if kind == "mf" else LINK.tx_symbols
    atol = 1e-9 if kind == "mf" else 0.7  # before the filter, pulses overlap
    np.testing.assert_allclose(dots.y, expected[:24].real, atol=atol)
    np.testing.assert_array_equal(dots.x, np.arange(24))


def test_spectrum_is_zero_db_in_band_and_reaches_the_noise_floor():
    for trace in viz.psd_fig(LINK).data:
        f, db = np.asarray(trace.x), np.asarray(trace.y)
        assert db[np.abs(f) < 0.3].mean() == pytest.approx(0, abs=0.3)
    received = viz.psd_fig(LINK, received=True).data[1]
    floor = np.asarray(received.y)[np.abs(received.x) > 1]
    assert floor.mean() == pytest.approx(10 * np.log10(LINK.n0), abs=0.3)


def test_constellation_separates_right_from_wrong():
    noisy = simulate_waveform(LinkConfig("16-QAM", "AWGN", 12, 2000))
    figure = viz.constellation_fig(noisy)
    wrong = (noisy.tx_bits != noisy.rx_bits).reshape(-1, 4).any(axis=1)
    assert len(_trace(figure, "Wrong decision").x) == wrong.sum() > 0
    assert len(_trace(figure, "Correct").x) == (~wrong).sum()


def test_goodput_chart_plots_intact_packets():
    figure = viz.goodput_fig(CURVES, 2e6, 1e-3)
    for curve in CURVES:
        expected = curve.scheme.bits_per_symbol * 2 * curve.packet_success
        np.testing.assert_allclose(_trace(figure, str(curve.scheme)).y, expected)
    rings = _trace(figure, "Fastest with BER ≤ 1e-03")
    np.testing.assert_allclose(rings.y[2:], [4, 8], rtol=0.15)
    assert np.all(np.isnan(rings.y[:2]))


def test_adaptive_chart_shows_the_run():
    run = run_adaptive(AdaptiveConfig(n_blocks=100))
    figure = viz.adaptive_fig(run)
    for scheme in Modulation:
        used = np.array([s is scheme for s in run.scheme])
        y = np.asarray(_trace(figure, str(scheme)).y, dtype=float)
        np.testing.assert_array_equal(y[used], run.esn0_true_db[used])
    dots = _trace(figure, "Measured")
    np.testing.assert_allclose(dots.y, (run.n_errors / run.n_bits)[run.n_errors > 0])


def test_comparison_chart_marks_an_error_free_run_as_a_bound():
    figure = viz.comparison_fig(["A", "B"], [1, 2], [0, 50], [10_000, 10_000], 1e-3)
    dots = figure.data[1]
    assert dots.y[0] == pytest.approx(3.8e-4, rel=0.02) and dots.y[1] == 5e-3
    assert list(dots.marker.symbol) == ["triangle-down-open", "circle"]
    assert dots.text[0].startswith("< ") and not dots.text[1].startswith("<")


def test_experiment_chart_draws_zero_error_points_as_bounds():
    figure = viz.experiment_fig({"A": CURVES, "B": CURVES[:1]})
    curve = CURVES[0]
    seen = curve.n_errors > 0
    assert 0 < seen.sum() < seen.size
    for name in ("A", "B"):
        line = _trace(figure, f"{name}, BPSK")
        np.testing.assert_array_equal(line.y[seen], curve.ber[seen])
        assert np.isnan(line.y[~seen]).all()
        bound = _trace(figure, f"{name}, BPSK, no errors")
        np.testing.assert_array_equal(bound.y, curve.ci_high[~seen])
    assert _trace(figure, "A, BPSK").line.dash != _trace(figure, "B, BPSK").line.dash


def test_history_chart_marks_every_switch():
    run = run_adaptive(AdaptiveConfig(n_blocks=100))
    switches = _trace(viz.history_fig(run), "Switch")
    expected = [n for n in range(1, 100) if run.scheme[n] is not run.scheme[n - 1]]
    assert list(switches.x) == expected and len(expected) == 4


def test_marked_link_sits_on_its_theory_curve():
    for axis in ("Es/N0", "Eb/N0"):
        marked = (Modulation.QPSK, 5.0, float(CURVES[1].theory_ber[1]))
        figure = viz.ber_fig(CURVES, axis=axis, marked=marked)
        line, ring = _trace(figure, "QPSK theory"), _trace(figure, "Your link, theory")
        at = np.exp(np.interp(ring.x[0], line.x, np.log(line.y)))
        assert ring.y[0] == pytest.approx(at, rel=0.02)
