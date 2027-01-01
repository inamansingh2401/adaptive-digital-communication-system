"""Every dashboard section must load, in both channels, without an exception."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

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
    app = _open(name, scheme=scheme, esn0=-5.0, n=100)
    assert not app.exception and not app.error


def test_invalid_settings_show_a_message():
    app = _open("ber-snr")
    grid = next(s for s in app.slider if s.label.startswith("SNR range"))
    grid.set_range(10, 10)
    app.button[0].click().run()
    assert not app.exception
    assert "SNR range is empty" in app.error[0].value
