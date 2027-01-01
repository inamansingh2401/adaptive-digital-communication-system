"""Every dashboard section must load, in both channels, without an exception."""

import re
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("streamlit")
from runner import percent, rate  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from adcs.config import DEFAULT_SEED, LinkConfig, StopRule  # noqa: E402
from adcs.simulation import simulate_waveform, sweep_ber  # noqa: E402

MAIN = Path(__file__).parents[1] / "app" / "main.py"
SECTIONS = ("control-center", "signal-lab", "channel-analyzer", "receiver-analysis",
            "performance-analytics", "adaptive-intelligence",
            "experiment-studio")  # fmt: skip


def _open(name: str, **state) -> AppTest:
    app = AppTest.from_string(f"import main\nmain.show({name!r})", default_timeout=60)
    for key, value in state.items():
        app.session_state[key] = value
    return app.run()


def test_main_page_loads():
    app = AppTest.from_file(str(MAIN), default_timeout=60).run()
    assert not app.exception and not app.error
    assert any(
        "Adaptive Digital Communication" in h.proto.body for h in app.get("html")
    )


@pytest.mark.parametrize("kind", ["AWGN", "Rayleigh"])
@pytest.mark.parametrize("name", SECTIONS)
def test_section_loads(name, kind):
    app = _open(name, kind=kind)
    assert not app.exception and not app.error


@pytest.mark.parametrize("scheme", ["BPSK", "16-QAM"])
@pytest.mark.parametrize(
    "name", ["signal-lab", "channel-analyzer", "receiver-analysis"]
)
def test_link_sections_load_for_every_scheme(name, scheme):
    app = _open(name, scheme=scheme, esn0=-5.0, n=128)
    assert not app.exception and not app.error


def test_invalid_settings_show_a_message():
    app = _open("performance-analytics")
    grid = next(s for s in app.slider if s.label.startswith("SNR range"))
    grid.set_range(10, 10)
    app.button[0].click().run()
    assert not app.exception
    assert "SNR range is empty" in app.error[0].value


def _metrics(app) -> dict:
    shown = {m.label: m.value for m in app.metric}
    shown["efficiency"] = {m.label: m.delta for m in app.metric}.get("Throughput")
    return shown


@pytest.mark.parametrize(
    "scheme, esn0", [("BPSK", 2.0), ("QPSK", 8.0), ("16-QAM", 14.0)]
)
def test_control_center_numbers_match_a_separate_calculation(scheme, esn0):
    shown = _metrics(
        _open("control-center", scheme=scheme, esn0=esn0, n=5000, rolloff=0.5)
    )
    r = simulate_waveform(LinkConfig(scheme, "AWGN", esn0, 5000, rolloff=0.5))
    wrong = r.tx_bits != r.rx_bits
    k = {"BPSK": 1, "QPSK": 2, "16-QAM": 4}[scheme]
    packets = wrong[: wrong.size // 128 * 128].reshape(-1, 128)
    goodput = k * np.mean(packets.sum(axis=1) == 0)
    assert _number(shown["BER"]) == pytest.approx(wrong.mean(), rel=0.05)
    receiver = _metrics(_open("receiver-analysis", scheme=scheme, esn0=esn0, n=5000,
                              rolloff=0.5))  # fmt: skip
    assert _number(receiver["Symbol error rate"]) == pytest.approx(
        wrong.reshape(-1, k).any(axis=1).mean(), rel=0.05
    )
    assert shown["Throughput"] == rate(goodput * 1e6)
    assert float(shown["efficiency"].split()[0]) == pytest.approx(
        goodput / 1.5, abs=6e-3
    )


def _number(text: str) -> float:
    plain = text.translate(str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-0123456789"))
    return float(plain.replace(" × 10", "e"))


def test_comparison_table_matches_a_separate_sweep():
    app = _open("performance-analytics", rolloff=0.5)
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
    app = _open("adaptive-intelligence")
    next(s for s in app.slider if s.label == "SNR range (dB)").set_range(25, 25)
    app.button[0].click().run()
    assert all(b.startswith("< ") for b in app.dataframe[-1].value["BER"])
    assert percent(398 / 400) == "99.5%"


def _status(app) -> str:
    """Return the text of the modulation status panel."""
    panel = next(
        h.proto.body for h in app.get("html") if "class='status'" in h.proto.body
    )
    return re.sub(r"<[^>]+>", " ", panel.split("class='scale'")[0])


@pytest.mark.parametrize(
    "esn0, scheme, reason",
    [
        (3.0, "BPSK", "No scheme reaches"),
        (10.0, "BPSK", "steps up to it only at 10.8 dB"),
        (11.0, "QPSK", "The fastest scheme that meets"),
        (20.0, "16-QAM", "The fastest scheme that meets"),
    ],
)
def test_auto_picks_the_scheme_and_says_why(esn0, scheme, reason):
    text = _status(_open("control-center", esn0=esn0))
    assert f" {scheme} " in text and reason in text


def test_auto_waits_for_hysteresis_only_on_the_way_up():
    app = _open("control-center", esn0=12.0)
    app.slider(key="esn0").set_value(10.0).run()
    assert " QPSK " in _status(app)
    app.slider(key="esn0").set_value(9.5).run()
    app.slider(key="esn0").set_value(10.0).run()
    assert " BPSK " in _status(app)


def test_panel_controls_change_the_sidebar_setting():
    app = _open("control-center", esn0=20.0)
    app.toggle(key="auto").set_value(False).run()
    assert app.session_state["scheme"] == "16-QAM"  # keeps the scheme in use
    app.selectbox(key="pick").set_value("BPSK").run()
    assert app.session_state["scheme"] == "BPSK" and " BPSK " in _status(app)
    app.toggle(key="auto").set_value(True).run()
    assert app.session_state["scheme"] == "Auto" and " 16-QAM " in _status(app)


def test_target_ber_moves_the_switching_point():
    assert " QPSK " in _status(_open("control-center", esn0=11.0, target="10⁻³"))
    assert " BPSK " in _status(_open("control-center", esn0=11.0, target="10⁻⁵"))


def test_live_mode_simulates_a_new_burst_each_time():
    app = _open("control-center", scheme="BPSK", esn0=2.0, live=True)
    totals = []
    for burst in range(1, 4):
        app.run()
        link = LinkConfig("BPSK", "AWGN", 2.0, seed=DEFAULT_SEED + burst)
        r = simulate_waveform(link)
        assert _number(_metrics(app)["BER"]) == pytest.approx(
            np.mean(r.tx_bits != r.rx_bits), rel=0.05
        )
        totals.append(app.session_state["bursts"]["bits"])
    assert totals == [4000, 6000, 8000]


def test_experiments_are_kept_and_match_a_separate_sweep():
    app = _open("experiment-studio")
    assert not app.dataframe
    run = next(b for b in app.button if b.label == "Run experiment")
    run.click().run()
    next(s for s in app.number_input if s.label == "Seed").set_value(7)
    next(b for b in app.button if b.label == "Run experiment").click().run()
    assert not app.exception and not app.error
    table = app.dataframe[0].value.set_index("Experiment")
    assert list(table.index) == ["Experiment 1", "Experiment 2"]
    assert list(table["Seed"]) == [DEFAULT_SEED, 7]
    grid = np.arange(0.0, 25.0, 3.0)
    for seed, shown in zip(table["Seed"], table["QPSK (dB)"], strict=True):
        curve = sweep_ber("QPSK", "Rayleigh", grid, StopRule(100, 200_000), seed)
        good = grid[curve.ci_high <= 1e-3]
        assert shown == (f"{good[0]:g}" if good.size else "not reached")


def test_evm_is_hidden_when_every_symbol_has_its_own_fade():
    app = _open("receiver-analysis", kind="Rayleigh")
    assert "EVM after equalisation" not in _metrics(app)
    app.toggle[1].set_value(False).run()
    assert "EVM after equalisation" in _metrics(app)
