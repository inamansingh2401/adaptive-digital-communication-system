import numpy as np
import pytest

from adcs import theory
from adcs.adaptive import (
    MARGIN_MAX_DB,
    AdaptiveController,
    decisions,
    next_scheme,
    thresholds,
)
from adcs.config import AdaptiveConfig, Modulation
from adcs.rng import stream
from adcs.simulation import run_adaptive

BPSK, QPSK, QAM16 = Modulation


def _schemes(levels, **settings):
    controller = AdaptiveController(AdaptiveConfig(**settings))
    return [controller.select(db) for db in levels]


def test_thresholds_follow_the_target():
    loose, strict = thresholds(1e-2), thresholds(1e-4)
    assert all(loose[s] < strict[s] for s in Modulation)
    np.testing.assert_allclose(
        list(thresholds(1e-3).values()), [6.79, 9.80, 16.54], atol=0.01
    )


def test_ramp_switches_at_the_threshold_going_down_and_above_it_going_up():
    t = thresholds(1e-3)
    up = np.arange(5, 22, 0.01)
    chosen = _schemes(up)
    assert up[chosen.index(QPSK)] == pytest.approx(t[QPSK] + 1, abs=0.011)
    assert up[chosen.index(QAM16)] == pytest.approx(t[QAM16] + 1, abs=0.011)
    down = up[::-1]
    chosen = _schemes(down)
    assert chosen[0] is QAM16
    assert down[chosen.index(QPSK)] == pytest.approx(t[QAM16], abs=0.011)
    assert down[chosen.index(BPSK)] == pytest.approx(t[QPSK], abs=0.011)


@pytest.mark.parametrize("db", [-5, 6.79, 9.8, 12, 16.6, 30])
def test_constant_snr_never_toggles(db):
    assert len(set(_schemes([db] * 50)[1:])) == 1


def test_hysteresis_reduces_switching_under_noisy_estimates():
    noisy = thresholds(1e-3)[QPSK] + stream(1, "noise").normal(0, 0.3, 2000)

    def switches(hysteresis):
        s = _schemes(noisy, hysteresis_db=hysteresis)
        return sum(a != b for a, b in zip(s, s[1:], strict=False))

    assert switches(1.0) < 0.1 * switches(0.0)


def test_large_jump_skips_the_middle_scheme():
    assert _schemes([30, 0, 30]) == [QAM16, BPSK, QAM16]


def test_below_bpsk_threshold_stays_on_bpsk_and_flags_it():
    controller = AdaptiveController(AdaptiveConfig())
    assert controller.select(6.0) is BPSK and not controller.target_reachable
    assert controller.select(7.0) is BPSK and controller.target_reachable


def test_bad_measured_ber_raises_the_margin_and_it_decays():
    controller = AdaptiveController(AdaptiveConfig())
    assert controller.select(17.6) is QAM16
    controller.report_ber(errors=40, bits=4096)
    assert controller.margin_db == 1
    assert controller.select(17.0) is QPSK
    for _ in range(50):
        controller.report_ber(errors=100, bits=4096)
    assert controller.margin_db <= MARGIN_MAX_DB
    for _ in range(100):
        controller.report_ber(errors=0, bits=4096)
    assert controller.margin_db == 0


def test_margin_ignores_blocks_where_no_scheme_could_work():
    controller = AdaptiveController(AdaptiveConfig())
    controller.select(0)
    controller.report_ber(errors=100, bits=1024)
    assert controller.margin_db == 0


def test_long_run_rayleigh_performance_matches_the_calculation():
    # 20 dB average SNR, exact current SNR, no hysteresis. Expected values are
    # exp(-threshold/mean) sums; independent of this code: 3.18 bits/symbol.
    gains = stream(1, "fading").exponential(size=100_000)
    db = 20 + 10 * np.log10(gains)
    schemes = _schemes(db, hysteresis_db=0)
    k = np.array([s.bits_per_symbol for s in schemes])
    assert k.mean() == pytest.approx(3.18, rel=0.01)
    errors = np.zeros(db.size)
    for scheme in Modulation:
        mask = np.array([s is scheme for s in schemes])
        errors[mask] = theory.ber(scheme, "AWGN", db[mask]) * k[mask]
    assert errors.sum() / k.sum() == pytest.approx(8.6e-4, rel=0.05)
    assert np.mean(db < thresholds(1e-3)[BPSK]) == pytest.approx(0.047, abs=0.003)


@pytest.mark.parametrize("channel", ["AWGN", "Rayleigh"])
@pytest.mark.parametrize("estimator", ["Perfect", "Pilot symbols"])
def test_every_listed_decision_follows_from_what_the_controller_saw(channel, estimator):
    config = AdaptiveConfig(channel=channel, estimator=estimator, n_blocks=400)
    trace = run_adaptive(config)
    log = decisions(trace)
    changed = [n for n in range(1, 400) if trace.scheme[n] is not trace.scheme[n - 1]]
    assert [d.block for d in log] == changed and changed
    for d in log:
        assert (d.before, d.after) == (trace.scheme[d.block - 1], trace.scheme[d.block])
        assert d.esn0_db >= d.limit_db if d.faster else d.esn0_db < d.limit_db


def test_next_scheme_depends_on_the_scheme_in_use():
    config = AdaptiveConfig()
    between = thresholds(1e-3)[QPSK] + 0.5
    assert next_scheme(BPSK, between, config) is BPSK
    assert next_scheme(QPSK, between, config) is QPSK
    assert next_scheme(QAM16, between, config) is QPSK
