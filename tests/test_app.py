"""Every dashboard section must load, in both channels, without an exception."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("streamlit")
from runner import percent, rate  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from adcs.config import LinkConfig, StopRule  # noqa: E402
from adcs.simulation import simulate_waveform, sweep_ber  # noqa: E402

MAIN = Path(__file__).parents[1] / "app" / "main.py"
SECTIONS = ("overview", "transmitter", "channel", "receiver", "constellation",
            "ber-snr", "adaptive", "comparison")  # fmt: skip


def _open(name: str, **state) -> AppTest:
    app = AppTest.from_string(
        f"import main\nmain.show({name!r}, main.link_settings())", default_timeout=60
    )
    for key, value in state.items():
        app.session_state[key] = value
    return app.run()


def test_main_page_loads():
    app = AppTest.from_file(str(MAIN), default_timeout=60).run()
    assert not app.exception and not app.error
    assert app.title[0].value == "Overview"


@pytest.mark.parametrize("kind", ["AWGN", "Rayleigh"])
@pytest.mark.parametrize("name", SECTIONS)
def test_section_loads(name, kind):
    app = _open(name, kind=kind)
    assert not app.exception and not app.error


@pytest.mark.parametrize("scheme", ["BPSK", "16-QAM"])
@pytest.mark.parametrize("name", ["transmitter", "receiver", "constellation"])
def test_link_sections_load_for_every_scheme(name, scheme):
    app = _open(name, scheme=scheme, esn0=-5.0, n=128)
    assert not app.exception and not app.error


def test_invalid_settings_show_a_message():
    app = _open("ber-snr")
    grid = next(s for s in app.slider if s.label.startswith("SNR range"))
    grid.set_range(10, 10)
    app.button[0].click().run()
    assert not app.exception
    assert "SNR range is empty" in app.error[0].value


def _metrics(app) -> dict:
    return {m.label: m.value for m in app.metric}


@pytest.mark.parametrize(
    "scheme, esn0", [("BPSK", 2.0), ("QPSK", 8.0), ("16-QAM", 14.0)]
)
def test_overview_numbers_match_a_separate_calculation(scheme, esn0):
    shown = _metrics(_open("overview", scheme=scheme, esn0=esn0, n=5000, rolloff=0.5))
    r = simulate_waveform(LinkConfig(scheme, "AWGN", esn0, 5000, rolloff=0.5))
    wrong = r.tx_bits != r.rx_bits
    k = {"BPSK": 1, "QPSK": 2, "16-QAM": 4}[scheme]
    packets = wrong[: wrong.size // 128 * 128].reshape(-1, 128)
    goodput = k * np.mean(packets.sum(axis=1) == 0)
    assert _number(shown["Bit error rate"]) == pytest.approx(wrong.mean(), rel=0.05)
    assert _number(shown["Symbol error rate"]) == pytest.approx(
        wrong.reshape(-1, k).any(axis=1).mean(), rel=0.05
    )
    assert shown["Goodput"] == rate(goodput * 1e6)
    assert float(shown["Efficiency (bit/s/Hz)"]) == pytest.approx(
        goodput / 1.5, abs=6e-3
    )


def _number(text: str) -> float:
    plain = text.translate(str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-0123456789"))
    return float(plain.replace(" × 10", "e"))


def test_comparison_table_matches_a_separate_sweep():
    app = _open("comparison", rolloff=0.5)
    table = app.dataframe[0].value.set_index("Scheme")
    db = next(s for s in app.select_slider if s.label.startswith("Compare")).value
    stop = StopRule(min_errors=200, max_bits=2_000_000)
    for scheme, row in table.iterrows():
        curve = sweep_ber(scheme, "AWGN", [db], stop)
        goodput = curve.goodput_bps(1e6)[0] / 1e6
        assert float(row["Goodput (Mbit/s)"]) == pytest.approx(goodput, abs=6e-4)
        assert float(row["Spectral efficiency (bit/s/Hz)"]) == pytest.approx(
            goodput / 1.5, abs=6e-4
        )


def test_error_free_runs_show_a_bound_and_shares_are_not_rounded_to_100():
    app = _open("comparison")
    next(s for s in app.slider if s.label == "SNR range (dB)").set_range(25, 25)
    app.button[-1].click().run()
    assert all(b.startswith("< ") for b in app.dataframe[-1].value["BER"])
    assert percent(398 / 400) == "99.5%"


def test_overview_says_when_the_adaptive_system_would_wait():
    assert (
        "steps up to it only at 10.8 dB" in _open("overview", esn0=10.0).info[0].value
    )
    assert "steps up" not in _open("overview", esn0=11.0).info[0].value


def test_evm_is_hidden_when_every_symbol_has_its_own_fade():
    app = _open("constellation", kind="Rayleigh")
    assert "EVM after equalisation" not in _metrics(app)
    app.toggle[1].set_value(False).run()
    assert "EVM after equalisation" in _metrics(app)
